//! The solves with the factors: one column at a time through the column kernels, or many
//! columns at once in row-major layout through BLAS-3.

use super::blas::Real;
use super::{MultifrontalFactors, MultifrontalSymbolic};
use crate::profile::{Stage, Timer};

/// Dot product with 8 independent accumulators (lets the compiler vectorize).
#[cfg_attr(target_arch = "x86_64", inline(always))]
#[cfg_attr(not(target_arch = "x86_64"), inline)]
pub fn dot<T: Real>(a: &[T], b: &[T]) -> T {
    let n = a.len().min(b.len());
    let mut acc = [T::default(); 8];
    let chunks = n / 8;
    for c in 0..chunks {
        let (aa, bb) = (&a[c * 8..c * 8 + 8], &b[c * 8..c * 8 + 8]);
        for l in 0..8 {
            acc[l] += aa[l] * bb[l];
        }
    }
    let mut s = T::default();
    for i in chunks * 8..n {
        s += a[i] * b[i];
    }
    for l in 0..8 {
        s += acc[l];
    }
    s
}

/// `y[i] -= Σ_b c_b[i] x_b`  (B columns per pass over y)
#[cfg_attr(target_arch = "x86_64", inline(always))]
#[cfg_attr(not(target_arch = "x86_64"), inline)]
fn axpy_block<T: Real, const B: usize>(y: &mut [T], c: [&[T]; B], x: [T; B]) {
    let n = y.len();
    // each column cut to the length of y: the index below is then known to be in bounds
    let c: [&[T]; B] = c.map(|s| &s[..n]);
    for i in 0..n {
        let mut acc = T::default();
        for b in 0..B {
            acc += c[b][i] * x[b];
        }
        y[i] -= acc;
    }
}

#[cfg_attr(target_arch = "x86_64", inline(always))]
#[cfg_attr(not(target_arch = "x86_64"), inline)]
fn columns_block<T: Real, const B: usize>(
    panel: &[T],
    r: usize,
    j: usize,
    lo: usize,
    hi: usize,
) -> [&[T]; B] {
    std::array::from_fn(|t| &panel[(j + t) * r + lo..(j + t) * r + hi])
}

/// Single-RHS triangular kernels on a supernode's dense panel (column-major, ld r):
/// B columns per pass, so the right-hand side is streamed once per B columns.
/// x = w[f..f+k]; L11 unit lower, U11 upper; gather accumulates L21 x (forward L pass)
/// or holds the gathered update rows (backward Lᵀ pass).
#[cfg_attr(target_arch = "x86_64", inline(always))]
fn l_solve<T: Real>(panel: &[T], r: usize, k: usize, x: &mut [T], gather: &mut [T]) {
    l_solve_block::<T, 8>(panel, r, k, x, gather)
}

#[cfg_attr(target_arch = "x86_64", inline(always))]
fn u_solve<T: Real>(panel: &[T], r: usize, k: usize, x: &mut [T]) {
    u_solve_block::<T, 8>(panel, r, k, x)
}

#[cfg_attr(target_arch = "x86_64", inline(always))]
fn l_solve_block<T: Real, const B: usize>(
    panel: &[T],
    r: usize,
    k: usize,
    x: &mut [T],
    gather: &mut [T],
) {
    let z = T::default();
    let mut j = 0;
    while j + B <= k {
        for a in 0..B {
            let xa = x[j + a];
            if xa != z {
                for b in a + 1..B {
                    x[j + b] -= panel[(j + a) * r + j + b] * xa;
                }
            }
        }
        let xs: [T; B] = std::array::from_fn(|t| x[j + t]);
        if xs.iter().any(|&v| v != z) {
            axpy_block(&mut x[j + B..k], columns_block::<T, B>(panel, r, j, j + B, k), xs);
            if r > k {
                axpy_block(gather, columns_block::<T, B>(panel, r, j, k, r), xs.map(|v| z - v));
            }
        }
        j += B;
    }
    for j in j..k {
        let xj = x[j];
        if xj != z {
            let col = &panel[j * r..(j + 1) * r];
            for (wv, &l) in x[j + 1..k].iter_mut().zip(&col[j + 1..k]) {
                *wv -= l * xj;
            }
            for (gv, &l) in gather.iter_mut().zip(&col[k..r]) {
                *gv += l * xj;
            }
        }
    }
}

#[cfg_attr(target_arch = "x86_64", inline(always))]
fn u_solve_block<T: Real, const B: usize>(panel: &[T], r: usize, k: usize, x: &mut [T]) {
    let z = T::default();
    let mut j = k;
    while j >= B {
        let j0 = j - B;
        for a in (0..B).rev() {
            let idx = j0 + a;
            let xa = x[idx] / panel[idx * r + idx];
            x[idx] = xa;
            if xa != z {
                for b in 0..a {
                    x[j0 + b] -= panel[idx * r + j0 + b] * xa;
                }
            }
        }
        let xs: [T; B] = std::array::from_fn(|t| x[j0 + t]);
        if j0 > 0 && xs.iter().any(|&v| v != z) {
            axpy_block(&mut x[..j0], columns_block::<T, B>(panel, r, j0, 0, j0), xs);
        }
        j = j0;
    }
    while j > 0 {
        j -= 1;
        let col = &panel[j * r..(j + 1) * r];
        let xj = x[j] / col[j];
        x[j] = xj;
        if xj != z {
            for (wv, &u) in x[..j].iter_mut().zip(&col[..j]) {
                *wv -= u * xj;
            }
        }
    }
}

// Transposed passes: one long dot product per column already streams each factor
// entry once at full width (8 accumulators), so taking four columns at a time gains nothing.
#[cfg_attr(target_arch = "x86_64", inline(always))]
fn ut_solve<T: Real>(panel: &[T], r: usize, k: usize, x: &mut [T]) {
    for j in 0..k {
        let col = &panel[j * r..(j + 1) * r];
        let v = x[j] - dot(&col[..j], &x[..j]);
        x[j] = v / col[j];
    }
}

#[cfg_attr(target_arch = "x86_64", inline(always))]
fn lt_solve<T: Real>(panel: &[T], r: usize, k: usize, x: &mut [T], gather: &[T]) {
    let rk = r - k;
    for j in (0..k).rev() {
        let col = &panel[j * r..(j + 1) * r];
        x[j] = x[j] - dot(&col[j + 1..k], &x[j + 1..k]) - dot(&col[k..r], &gather[..rk]);
    }
}

/// d −= c · s over one row of right-hand sides.
#[inline(always)]
fn row_axpy<T: Real>(d: &mut [T], s: &[T], c: T) {
    for (d, &s) in d.iter_mut().zip(s) {
        *d -= c * s;
    }
}

/// A multi-RHS solve step (q·k·r flops) from which the BLAS gets its threads.
const ROW_MAJOR_BLAS_PARALLEL_FLOPS: f64 = 2e7;

/// BLAS thread setting of a multi-RHS solve: one thread, except on big fronts.
struct BlasMode {
    threads: usize,
    guard: Option<crate::blas_threads::BlasThreadsGuard>,
}

impl BlasMode {
    #[inline]
    fn set(&mut self, big: bool) {
        if self.threads <= 1 {
            return;
        }
        let boosted = self.guard.as_ref().is_some_and(|g| g.allows_threads());
        if big != boosted {
            self.guard = None; // release before taking the other kind
            self.guard = Some(if big {
                crate::blas_threads::allow_threads(self.threads)
            } else {
                crate::blas_threads::hold_to_one_thread()
            });
        }
    }
}

impl MultifrontalSymbolic {
    /// X := B⁻¹ X or B⁻ᵀ X for `nrhs` columns in row-major ("interleaved") layout,
    /// x[i * nrhs + c], X in block-local (old) numbering. `w` is scratch of m·nrhs
    /// values, `g` of max_front·nrhs.
    ///
    /// A supernode's pivot rows are then one contiguous nrhs×k column-major block
    /// (Y = Xᵀ), so the triangular solves and updates are right-side BLAS-3 calls on
    /// the data in place, and gathers/scatters move whole contiguous rows. Supernodes
    /// whose right-hand side is still zero are skipped (sparse RHS, e.g. A⁻¹ columns).
    ///
    /// `hand_kernel_columns`: supernodes with at most this many pivot columns take the hand-written
    /// kernels instead of a TRSM and a GEMM (`Tuning::hand_kernel_columns`, 16 by
    /// default). Most supernodes of an LCA matrix have a handful of columns: two BLAS
    /// calls on a k of 1 to 8 cost more in call overhead than in flops, by a wide margin
    /// with OpenBLAS and MKL and by less with Accelerate. 0 = BLAS only.
    ///
    /// `threads`: those of the factorization, which the BLAS may use on a big front.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_row_major<T: Real>(
        &self,
        factors: &MultifrontalFactors<T>,
        x: &mut [T],
        nrhs: usize,
        transpose: bool,
        hand_kernel_columns: usize,
        threads: usize,
        w: &mut [T],
        g: &mut [T],
    ) {
        // The BLAS calls here are on fronts too small for BLAS threads to pay, with one
        // exception: a block of right-hand sides on a big front (the dense root), when
        // the caller is not itself one of several workers splitting the columns.
        let blas_thread_count = if rayon::current_thread_index().is_some() { 1 } else { threads };
        let mut blas = BlasMode {
            threads: blas_thread_count,
            guard: Some(crate::blas_threads::hold_to_one_thread()),
        };
        let blas = &mut blas;
        crate::simd::run(
            #[inline(always)]
            || {
                self.solve_row_major_impl(
                    factors,
                    x,
                    nrhs,
                    transpose,
                    hand_kernel_columns,
                    w,
                    g,
                    blas,
                )
            },
        )
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn solve_row_major_impl<T: Real>(
        &self,
        factors: &MultifrontalFactors<T>,
        x: &mut [T],
        nrhs: usize,
        transpose: bool,
        hand_kernel_columns: usize,
        w: &mut [T],
        g: &mut [T],
        blas: &mut BlasMode,
    ) {
        let q = nrhs;
        for (k, &o) in self.perm.iter().enumerate() {
            w[k * q..(k + 1) * q].copy_from_slice(&x[o * q..(o + 1) * q]);
        }
        let zero = T::default();
        let swap_rows = |w: &mut [T], a: usize, b: usize| {
            if a != b {
                let (lo, hi) = (a.min(b), a.max(b));
                let (l, h) = w.split_at_mut(hi * q);
                l[lo * q..(lo + 1) * q].swap_with_slice(&mut h[..q]);
            }
        };
        for pass in 0..2 {
            let fwd = pass == 0;
            let n_supernodes = self.supernodes.len();
            for t in 0..n_supernodes {
                let s = if fwd { t } else { n_supernodes - 1 - t };
                let supernode = &self.supernodes[s];
                let (f, r, k) =
                    (supernode.first, supernode.rows.len(), supernode.last - supernode.first);
                let rk = r - k;
                let l_panel = &factors.l_panels[s];
                let u_panel = &factors.u_panels[s];
                let piv = &factors.ipiv[s];
                let rows = &supernode.rows[k..];
                let gt = &mut g[..rk * q];
                blas.set(
                    k > hand_kernel_columns
                        && (q * k) as f64 * r as f64 >= ROW_MAJOR_BLAS_PARALLEL_FLOPS,
                );
                if fwd {
                    if w[f * q..(f + k) * q].iter().all(|&v| v == zero) {
                        continue;
                    }
                    if !transpose {
                        for t in 0..k {
                            swap_rows(w, f + t, f + piv[t] as usize - 1);
                        }
                    }
                    if k <= hand_kernel_columns {
                        // y_j final in turn, pushed at once to the later pivot rows and
                        // to the update rows (all of them after the supernode)
                        let (head, tail) = w.split_at_mut((f + k) * q);
                        let y = &mut head[f * q..];
                        for j in 0..k {
                            let (yj, rest) = y[j * q..].split_at_mut(q);
                            if transpose {
                                let d = l_panel[j * r + j];
                                yj.iter_mut().for_each(|v| *v = *v / d);
                            }
                            if yj.iter().all(|&v| v == zero) {
                                continue;
                            }
                            for i in j + 1..k {
                                let c =
                                    if transpose { l_panel[i * r + j] } else { l_panel[j * r + i] };
                                if c != zero {
                                    row_axpy(&mut rest[(i - j - 1) * q..(i - j) * q], yj, c);
                                }
                            }
                            for (t, &row) in rows.iter().enumerate() {
                                let c = if transpose {
                                    u_panel[t * k + j]
                                } else {
                                    l_panel[j * r + k + t]
                                };
                                if c != zero {
                                    let o = (row - f - k) * q;
                                    row_axpy(&mut tail[o..o + q], yj, c);
                                }
                            }
                        }
                        continue;
                    }
                    let y = &mut w[f * q..(f + k) * q];
                    // Pivot rows that are still zero ahead of the first non-zero one stay
                    // zero in a forward substitution: the solve starts at that row. The
                    // columns of an inverse, taken in elimination order, skip half of the
                    // forward work of a dense front this way (n³/3 instead of n³ flops,
                    // the count of LAPACK's getri).
                    let j0 = y
                        .chunks_exact(q)
                        .position(|row| row.iter().any(|&v| v != zero))
                        .unwrap_or(k);
                    let (y, kk) = (&mut y[j0 * q..], k - j0);
                    if !transpose {
                        // X ← L11⁻¹ X  ⇔  Y ← Y L11⁻ᵀ ;  Gᵀ = Y L21ᵀ
                        T::trsm(false, false, true, true, q, kk, &l_panel[j0 * r + j0..], r, y, q);
                        if rk > 0 {
                            T::gemm(
                                false,
                                true,
                                q,
                                rk,
                                kk,
                                1.0,
                                y,
                                q,
                                &l_panel[j0 * r + k..],
                                r,
                                0.0,
                                gt,
                                q,
                            );
                        }
                    } else {
                        // X ← U11⁻ᵀ X  ⇔  Y ← Y U11⁻¹ ;  Gᵀ = Y U12
                        T::trsm(false, true, false, false, q, kk, &l_panel[j0 * r + j0..], r, y, q);
                        if rk > 0 {
                            T::gemm(
                                false,
                                false,
                                q,
                                rk,
                                kk,
                                1.0,
                                y,
                                q,
                                &u_panel[j0..],
                                k,
                                0.0,
                                gt,
                                q,
                            );
                        }
                    }
                    for (t, &row) in rows.iter().enumerate() {
                        let dst = &mut w[row * q..(row + 1) * q];
                        for (d, &v) in dst.iter_mut().zip(&gt[t * q..(t + 1) * q]) {
                            *d -= v;
                        }
                    }
                } else if k <= hand_kernel_columns {
                    let (head, tail) = w.split_at_mut((f + k) * q);
                    let y = &mut head[f * q..];
                    let mut any = y.iter().any(|&v| v != zero);
                    for (t, &row) in rows.iter().enumerate() {
                        let o = (row - f - k) * q;
                        let gt = &tail[o..o + q];
                        if gt.iter().all(|&v| v == zero) {
                            continue;
                        }
                        any = true;
                        for j in 0..k {
                            let c =
                                if transpose { l_panel[j * r + k + t] } else { u_panel[t * k + j] };
                            if c != zero {
                                row_axpy(&mut y[j * q..(j + 1) * q], gt, c);
                            }
                        }
                    }
                    if !any {
                        continue;
                    }
                    for j in (0..k).rev() {
                        let (before, from) = y.split_at_mut(j * q);
                        let (yj, after) = from.split_at_mut(q);
                        if transpose {
                            // unit Lᵀ: y_j −= Σ_{i>j} L_ij y_i
                            for i in j + 1..k {
                                let c = l_panel[j * r + i];
                                if c != zero {
                                    row_axpy(yj, &after[(i - j - 1) * q..(i - j) * q], c);
                                }
                            }
                        } else {
                            let d = l_panel[j * r + j];
                            yj.iter_mut().for_each(|v| *v = *v / d);
                            for i in 0..j {
                                let c = l_panel[j * r + i];
                                if c != zero {
                                    row_axpy(&mut before[i * q..(i + 1) * q], yj, c);
                                }
                            }
                        }
                    }
                    if transpose {
                        for t in (0..k).rev() {
                            swap_rows(w, f + t, f + piv[t] as usize - 1);
                        }
                    }
                } else {
                    let mut gz = true;
                    for (t, &row) in rows.iter().enumerate() {
                        let src = &w[row * q..(row + 1) * q];
                        gt[t * q..(t + 1) * q].copy_from_slice(src);
                        gz = gz && src.iter().all(|&v| v == zero);
                    }
                    let y = &mut w[f * q..(f + k) * q];
                    if gz && y.iter().all(|&v| v == zero) {
                        continue;
                    }
                    if !transpose {
                        // X ← U11⁻¹ (X − U12 G)  ⇔  Y ← (Y − Gᵀ U12ᵀ) U11⁻ᵀ
                        if rk > 0 && !gz {
                            T::gemm(false, true, q, k, rk, -1.0, gt, q, u_panel, k, 1.0, y, q);
                        }
                        T::trsm(false, true, true, false, q, k, l_panel, r, y, q);
                    } else {
                        // X ← L11⁻ᵀ (X − L21ᵀ G)  ⇔  Y ← (Y − Gᵀ L21) L11⁻¹, then pivots
                        if rk > 0 && !gz {
                            T::gemm(
                                false,
                                false,
                                q,
                                k,
                                rk,
                                -1.0,
                                gt,
                                q,
                                &l_panel[k..],
                                r,
                                1.0,
                                y,
                                q,
                            );
                        }
                        T::trsm(false, false, false, true, q, k, l_panel, r, y, q);
                        for t in (0..k).rev() {
                            swap_rows(w, f + t, f + piv[t] as usize - 1);
                        }
                    }
                }
            }
        }
        for (k, &o) in self.perm.iter().enumerate() {
            x[o * q..(o + 1) * q].copy_from_slice(&w[k * q..(k + 1) * q]);
        }
    }

    /// x (m × nrhs, column-major) := B⁻¹ x or B⁻ᵀ x, one column after the other through
    /// the hand-written column kernels. For one right-hand side and for small batches
    /// (the caller sends more than 4 to `solve_row_major`). `w` is m × nrhs of scratch, `g` the
    /// rows of the largest front (`max_front`).
    pub fn solve<T: Real>(
        &self,
        factors: &MultifrontalFactors<T>,
        x: &mut [T],
        nrhs: usize,
        transpose: bool,
        w: &mut [T],
        g: &mut [T],
    ) {
        crate::simd::run(
            #[inline(always)]
            || self.solve_impl(factors, x, nrhs, transpose, w, g),
        )
    }

    #[inline(always)]
    fn solve_impl<T: Real>(
        &self,
        factors: &MultifrontalFactors<T>,
        x: &mut [T],
        nrhs: usize,
        transpose: bool,
        w: &mut [T],
        g: &mut [T],
    ) {
        let m = self.m;
        for c in 0..nrhs {
            for (k, &o) in self.perm.iter().enumerate() {
                w[c * m + k] = x[c * m + o];
            }
        }
        // hand-written column kernels, one right-hand side after the other (a BLAS call
        // per supernode costs more than the work at these sizes; batches go to `solve_row_major`)
        let zero = T::default();
        for pass in 0..2 {
            let fwd = pass == 0;
            let order: Box<dyn Iterator<Item = usize>> = if fwd {
                Box::new(0..self.supernodes.len())
            } else {
                Box::new((0..self.supernodes.len()).rev())
            };
            for s in order {
                let supernode = &self.supernodes[s];
                let (f, r, k) =
                    (supernode.first, supernode.rows.len(), supernode.last - supernode.first);
                let rk = r - k;
                let l_panel = &factors.l_panels[s];
                let u_panel = &factors.u_panels[s];
                let piv = &factors.ipiv[s];
                let rows = &supernode.rows[k..];
                // which triangular system this pass handles
                // !transpose: pass0 = L (fwd), pass1 = U (bwd)
                //  transpose: pass0 = Uᵀ (fwd), pass1 = Lᵀ (bwd)
                let t_sn = Timer::start();
                for c in 0..nrhs {
                    let wc = &mut w[c * m..(c + 1) * m];
                    match (transpose, fwd) {
                        (false, true) => {
                            // sparse right-hand side (a unit demand): nothing to
                            // eliminate in this supernode
                            if wc[f..f + k].iter().all(|&v| v == zero) {
                                continue;
                            }
                            for t in 0..k {
                                let p = piv[t] as usize - 1;
                                if p != t {
                                    wc.swap(f + t, f + p);
                                }
                            }
                            let gather = &mut g[..rk];
                            gather.iter_mut().for_each(|v| *v = zero);
                            l_solve(l_panel, r, k, &mut wc[f..f + k], gather);
                            for (t, &row) in rows.iter().enumerate() {
                                wc[row] -= gather[t];
                            }
                        }
                        (false, false) => {
                            let mut any = false;
                            for (t, &row) in rows.iter().enumerate() {
                                g[t] = wc[row];
                                any |= g[t] != zero;
                            }
                            if !any && wc[f..f + k].iter().all(|&v| v == zero) {
                                continue;
                            }
                            let ur = &factors.u_rows[s];
                            if !ur.is_empty() {
                                for t in 0..k {
                                    wc[f + t] -= dot(&ur[t * rk..(t + 1) * rk], &g[..rk]);
                                }
                                u_solve(l_panel, r, k, &mut wc[f..f + k]);
                                continue;
                            }
                            for j in 0..rk {
                                let xr = g[j];
                                if xr != zero {
                                    let col = &u_panel[j * k..(j + 1) * k];
                                    for (wv, &u) in wc[f..f + k].iter_mut().zip(col) {
                                        *wv -= u * xr;
                                    }
                                }
                            }
                            u_solve(l_panel, r, k, &mut wc[f..f + k]);
                        }
                        (true, true) => {
                            // Uᵀ: x_j = (x_j - Σ_{i<j} U_ij x_i) / U_jj, then push to rows
                            if wc[f..f + k].iter().all(|&v| v == zero) {
                                continue;
                            }
                            ut_solve(l_panel, r, k, &mut wc[f..f + k]);
                            let ur = &factors.u_rows[s];
                            if !ur.is_empty() {
                                let gather = &mut g[..rk];
                                gather.iter_mut().for_each(|v| *v = zero);
                                for t in 0..k {
                                    let xt = wc[f + t];
                                    if xt != zero {
                                        for (gv, &u) in
                                            gather.iter_mut().zip(&ur[t * rk..(t + 1) * rk])
                                        {
                                            *gv += u * xt;
                                        }
                                    }
                                }
                                for (t, &row) in rows.iter().enumerate() {
                                    wc[row] -= gather[t];
                                }
                                continue;
                            }
                            for j in 0..rk {
                                let col = &u_panel[j * k..(j + 1) * k];
                                wc[rows[j]] -= dot(col, &wc[f..f + k]);
                            }
                        }
                        (true, false) => {
                            // gather the update rows once, then contiguous dot products
                            let mut any = false;
                            for (t, &row) in rows.iter().enumerate() {
                                g[t] = wc[row];
                                any |= g[t] != zero;
                            }
                            if !any && wc[f..f + k].iter().all(|&v| v == zero) {
                                continue;
                            }
                            lt_solve(l_panel, r, k, &mut wc[f..f + k], &g[..rk]);
                            for t in (0..k).rev() {
                                let p = piv[t] as usize - 1;
                                if p != t {
                                    wc.swap(f + t, f + p);
                                }
                            }
                        }
                    }
                }
                t_sn.add(if k >= 256 { Stage::SolveBigFronts } else { Stage::SolveSmallFronts });
            }
        }
        for c in 0..nrhs {
            for (k, &o) in self.perm.iter().enumerate() {
                x[c * m + o] = w[c * m + k];
            }
        }
    }
}
