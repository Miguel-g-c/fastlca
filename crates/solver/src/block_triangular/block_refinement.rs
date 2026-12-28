//! Solves of a block with multifrontal factors, in the precision of the factorization:
//! products with the block, refinement of f32 factors in f64 (plain or by GMRES), and
//! f64 factors made on demand.

use super::{
    Block, MixedFactors, Multifrontal, MultifrontalBlock, PARALLEL_MATVEC_NNZ, PROMOTE_RHS,
};
use crate::least_squares::LeastSquares;
use crate::multifrontal::{MultifrontalFactors, MultifrontalSymbolic, factor_parallel};
use std::sync::atomic::Ordering::Relaxed;

/// y = B x (or Bᵀ x) for a block of m columns in compressed columns. A function of its
/// own with the block as slices, and each column as a pair of slices: the inner loop is
/// then compiled once, with one bounds check (the row). Inlined in its callers, the same
/// loop runs slower at some of them, depending on what surrounds it.
#[inline(never)]
fn block_matvec(
    m: usize,
    colptr: &[usize],
    rowidx: &[usize],
    vals: &[f64],
    x: &[f64],
    y: &mut [f64],
    transpose: bool,
) {
    if transpose {
        for j in 0..m {
            let (lo, hi) = (colptr[j], colptr[j + 1]);
            let mut s = 0.0;
            for (&i, &v) in rowidx[lo..hi].iter().zip(&vals[lo..hi]) {
                s += v * x[i];
            }
            y[j] = s;
        }
    } else {
        y[..m].iter_mut().for_each(|v| *v = 0.0);
        for j in 0..m {
            let (lo, hi) = (colptr[j], colptr[j + 1]);
            let xj = x[j];
            for (&i, &v) in rowidx[lo..hi].iter().zip(&vals[lo..hi]) {
                y[i] += v * xj;
            }
        }
    }
}

/// Mixed precision refines to this componentwise backward error ... The test is the
/// plain componentwise one, with no floor under the scale of a residual component: with
/// diagonal pivots refinement converges in every component, and a floor would only hide
/// errors in small supply entries.
const REFINE_TOLERANCE: f64 = 1e-13;
/// ... and accepts this much when refinement stops improving (the attainable floor);
/// above it the pattern switches to f64 factors.
const REFINE_ACCEPT: f64 = 1e-11;
/// Refinement passes (or right-hand sides in one call) after which f64 factors are cheaper
/// than more refinement: an f64 factorization costs about this many solves.
const PROMOTE_SPENT: usize = 32;
/// Refinement passes of a batch at most. A column that still improves after them, but is not
/// at `REFINE_ACCEPT`, has not converged.
const MAX_BATCH_PASSES: usize = 30;

/// The part of one equation in the componentwise backward error, |r| / den: 0 where its terms
/// underflowed, and infinite when the solution is not finite. (Then |r| / den is NaN, which a
/// maximum drops: the solution would count as exact.)
#[inline(always)]
fn equation_error(r: f64, den: f64) -> f64 {
    if r == 0.0 || den <= crate::matrix::BACKWARD_ERROR_UNDERFLOW {
        return 0.0;
    }
    let error = r.abs() / den;
    if error.is_nan() { f64::INFINITY } else { error }
}

impl<'a> Block<'a> {
    /// y = B x, or Bᵀ x.
    #[inline(always)]
    fn matvec(&self, x: &[f64], y: &mut [f64], transpose: bool) {
        let vals = self.values();
        if vals.len() >= PARALLEL_MATVEC_NNZ
            && let Some(pool) = self.settings.threads.pool()
        {
            return self.matvec_parallel(pool, x, y, transpose);
        }
        let (colptr, rowidx) = self.pattern_arrays();
        block_matvec(self.pattern.m, colptr, rowidx, vals, x, y, transpose)
    }

    /// `matvec` on the factorization's threads, for blocks with millions of entries (dense
    /// input-output tables, where the products of a mixed-precision refinement cost more
    /// than its triangular solves). Bᵀx splits the columns; Bx splits the columns too, each
    /// part adding into its own vector, and the parts are summed in order (the number of
    /// parts depends on the thread count only, so a run is reproducible).
    #[inline(never)]
    fn matvec_parallel(
        &self,
        pool: crate::threads::Pool,
        x: &[f64],
        y: &mut [f64],
        transpose: bool,
    ) {
        use rayon::prelude::*;
        let m = self.pattern.m;
        let vals = self.values();
        let (colptr, rowidx) = self.pattern_arrays();
        let chunk = m.div_ceil(self.settings.threads.count()).max(1);
        pool.install(|| {
            if transpose {
                y[..m].par_chunks_mut(chunk).enumerate().for_each(|(t, ys)| {
                    for (j, yj) in (t * chunk..).zip(ys.iter_mut()) {
                        let mut s = 0.0;
                        for p in colptr[j]..colptr[j + 1] {
                            s += vals[p] * x[rowidx[p]];
                        }
                        *yj = s;
                    }
                });
            } else {
                let parts: Vec<Vec<f64>> = (0..m.div_ceil(chunk))
                    .into_par_iter()
                    .map(|t| {
                        let mut acc = vec![0f64; m];
                        for j in t * chunk..((t + 1) * chunk).min(m) {
                            let xj = x[j];
                            for p in colptr[j]..colptr[j + 1] {
                                acc[rowidx[p]] += vals[p] * xj;
                            }
                        }
                        acc
                    })
                    .collect();
                y[..m].iter_mut().for_each(|v| *v = 0.0);
                for acc in &parts {
                    y[..m].iter_mut().zip(acc).for_each(|(v, a)| *v += a);
                }
            }
        });
    }

    /// y += |B| |x| (or |Bᵀ| |x|), one right-hand side.
    fn abs_matvec(&self, x: &[f64], y: &mut [f64], transpose: bool) {
        let vals = self.values();
        let (colptr, rowidx) = self.pattern_arrays();
        for j in 0..self.pattern.m {
            for p in colptr[j]..colptr[j + 1] {
                let (i, v) = (rowidx[p], vals[p].abs());
                if transpose { y[j] += v * x[i].abs() } else { y[i] += v * x[j].abs() }
            }
        }
    }

    /// y += |B| |x| row-major with q right-hand sides.
    fn abs_matvec_row_major(&self, x: &[f64], y: &mut [f64], q: usize, transpose: bool) {
        let vals = self.values();
        let (colptr, rowidx) = self.pattern_arrays();
        for j in 0..self.pattern.m {
            for p in colptr[j]..colptr[j + 1] {
                let (i, v) = (rowidx[p], vals[p].abs());
                let (src, dst) = if transpose { (i, j) } else { (j, i) };
                let (xs, ys) = (&x[src * q..(src + 1) * q], &mut y[dst * q..(dst + 1) * q]);
                for (d, &xv) in ys.iter_mut().zip(xs) {
                    *d += v * xv.abs();
                }
            }
        }
    }

    /// y = B x or Bᵀ x for q right-hand sides in row-major layout (x[i * q + c]).
    fn matvec_row_major(&self, x: &[f64], y: &mut [f64], q: usize, transpose: bool) {
        let m = self.pattern.m;
        let vals = self.values();
        let (colptr, rowidx) = self.pattern_arrays();
        y[..m * q].iter_mut().for_each(|v| *v = 0.0);
        for j in 0..m {
            for p in colptr[j]..colptr[j + 1] {
                let (i, v) = (rowidx[p], vals[p]);
                let (src, dst) = if transpose { (i, j) } else { (j, i) };
                let (xs, ys) = (&x[src * q..(src + 1) * q], &mut y[dst * q..(dst + 1) * q]);
                for (d, &xv) in ys.iter_mut().zip(xs) {
                    *d += v * xv;
                }
            }
        }
    }

    /// The f64 factors of a block in mixed precision, for a solve with `q` right-hand sides that
    /// is better off with them: refinement stalled, or costs more. A refinement step on a
    /// dense block is a product with it, as expensive as a solve. Made once, on first need, on
    /// threads of their own (`Threads::on_own_threads`: jobs of a batch split over this
    /// factorization's threads may wait for them). None: refine, or there are none.
    fn f64_on_demand(
        &self,
        symbolic: &MultifrontalSymbolic,
        mixed: &'a MixedFactors,
        q: usize,
    ) -> Option<&'a MultifrontalFactors<f64>> {
        let cheaper = || {
            q >= PROMOTE_SPENT
                || mixed.spent.load(Relaxed) >= PROMOTE_SPENT
                || q >= PROMOTE_RHS && self.pattern.is_dense()
        };
        let settings = &self.settings;
        if !mixed.stalled.load(Relaxed) && !(settings.tuning.promote_to_f64 && cheaper()) {
            return None;
        }
        let make = || {
            settings.threads.on_own_threads(|own| {
                let context = settings.context(&mixed.pivot_needed, own);
                factor_parallel::<f64>(symbolic, self.values(), context)
            })
        };
        mixed.double.get_or_init(make).as_ref()
    }

    /// One pass through f64 factors, column-major.
    fn solve_f64(
        &self,
        symbolic: &MultifrontalSymbolic,
        factors: &MultifrontalFactors<f64>,
        x: &mut [f64],
        nrhs: usize,
        transpose: bool,
    ) {
        let mut w = vec![0f64; self.pattern.m * nrhs];
        let mut g = vec![0f64; symbolic.max_front];
        symbolic.solve(factors, x, nrhs, transpose, &mut w, &mut g)
    }

    /// One pass through f64 factors, row-major.
    fn solve_row_major_f64(
        &self,
        symbolic: &MultifrontalSymbolic,
        factors: &MultifrontalFactors<f64>,
        x: &mut [f64],
        q: usize,
        transpose: bool,
    ) {
        let m = self.pattern.m;
        let mut w = vec![0f64; m * q];
        let mut g = vec![0f64; symbolic.max_front * q];
        symbolic.solve_row_major(
            factors,
            &mut x[..m * q],
            q,
            transpose,
            self.settings.tuning.hand_kernel_columns,
            self.settings.threads.count(),
            &mut w,
            &mut g,
        )
    }

    /// Row-major multi-RHS solve through the multifrontal factors (see multifrontal::solve_row_major).
    pub(super) fn multifrontal_solve_row_major(
        &self,
        c: MultifrontalBlock<'a>,
        x: &mut [f64],
        q: usize,
        transpose: bool,
    ) {
        let m = self.pattern.m;
        let (factors, mixed) = match c.factors {
            Multifrontal::F64(factors) => {
                return self.solve_row_major_f64(c.symbolic, factors, x, q, transpose);
            }
            Multifrontal::F32(factors) => (factors, None),
            Multifrontal::Mixed(mixed) => {
                if let Some(factors) = self.f64_on_demand(c.symbolic, mixed, q) {
                    return self.solve_row_major_f64(c.symbolic, factors, x, q, transpose);
                }
                (&mixed.single, Some(mixed))
            }
        };
        let mut w32 = vec![0f32; m * q];
        let mut g32 = vec![0f32; c.symbolic.max_front * q];
        // each column scaled to 1 for the f32 solve (demands of 1e60 or 1e-60 would
        // leave the f32 range)
        let mut column_scales = vec![0f64; q];
        for row in x[..m * q].chunks_exact(q) {
            for c in 0..q {
                column_scales[c] = column_scales[c].max(row[c].abs());
            }
        }
        column_scales.iter_mut().for_each(|v| {
            if *v == 0.0 {
                *v = 1.0
            }
        });
        let mut d: Vec<f32> = x[..m * q]
            .chunks_exact(q)
            .flat_map(|row| row.iter().zip(&column_scales).map(|(&v, &s)| (v / s) as f32))
            .collect();
        c.symbolic.solve_row_major(
            factors,
            &mut d,
            q,
            transpose,
            self.settings.tuning.hand_kernel_columns,
            self.settings.threads.count(),
            &mut w32,
            &mut g32,
        );
        let Some(mixed) = mixed else {
            for (row, row_of_d) in x[..m * q].chunks_exact_mut(q).zip(d.chunks_exact(q)) {
                for c in 0..q {
                    row[c] = row_of_d[c] as f64 * column_scales[c];
                }
            }
            return;
        };
        // f64 iterative refinement on all columns together, to componentwise
        // backward error max_i |r_i| / (|B||x| + |b|)_i (Oettli–Prager): the normwise
        // test accepts f32-rounded large components on badly scaled matrices, and a process
        // database whose units differ by many orders of magnitude is one
        let dense = self.pattern.is_dense();
        let b = x[..m * q].to_vec();
        let mut solution: Vec<f64> = d
            .chunks_exact(q)
            .flat_map(|row_of_d| row_of_d.iter().zip(&column_scales).map(|(&v, &s)| v as f64 * s))
            .collect();
        let mut ax = vec![0f64; m * q];
        let mut den = vec![0f64; m * q];
        let mut err = vec![f64::INFINITY; q];
        let mut prev = vec![f64::INFINITY; q];
        let mut done_col = vec![false; q];
        for it in 0..MAX_BATCH_PASSES {
            self.matvec_row_major(&solution, &mut ax, q, transpose);
            if dense {
                // one unit throughout (monetary tables): the normwise bound, which
                // saves a product with the block per pass
                let mut x_norm = vec![0f64; q];
                let mut b_norm = vec![0f64; q];
                for i in 0..m {
                    for c in 0..q {
                        x_norm[c] = x_norm[c].max(solution[i * q + c].abs());
                        b_norm[c] = b_norm[c].max(b[i * q + c].abs());
                    }
                }
                for row in den.chunks_exact_mut(q) {
                    for c in 0..q {
                        row[c] = 0.01 * (mixed.max_abs * x_norm[c] + b_norm[c]);
                    }
                }
            } else {
                for (dv, bv) in den.iter_mut().zip(&b) {
                    *dv = bv.abs();
                }
                self.abs_matvec_row_major(&solution, &mut den, q, transpose);
            }
            prev.copy_from_slice(&err);
            err.iter_mut().for_each(|v| *v = 0.0);
            for i in 0..m {
                for c in 0..q {
                    let rv = b[i * q + c] - ax[i * q + c];
                    ax[i * q + c] = rv;
                    err[c] = err[c].max(equation_error(rv, den[i * q + c]));
                }
            }
            let mut promote = false;
            for c2 in 0..q {
                if done_col[c2] {
                    continue;
                }
                if err[c2] <= REFINE_TOLERANCE {
                    done_col[c2] = true;
                } else if err[c2].is_infinite() {
                    // beyond the range of f32, unless the right-hand side is the cause
                    let finite = b.iter().skip(c2).step_by(q).all(|v| v.is_finite());
                    done_col[c2] = !finite;
                    promote |= finite;
                } else if it + 1 == MAX_BATCH_PASSES || it >= 2 && err[c2] > 0.5 * prev[c2] {
                    // no longer improving: the attainable floor, or f32 factors too weak
                    if err[c2] <= REFINE_ACCEPT {
                        done_col[c2] = true;
                    } else {
                        promote = true;
                    }
                }
            }
            if promote {
                // not converging with f32 factors: f64 factors from now on
                mixed.stalled.store(true, Relaxed);
                if let Some(factors) = self.f64_on_demand(c.symbolic, mixed, q) {
                    x[..m * q].copy_from_slice(&b);
                    return self.solve_row_major_f64(c.symbolic, factors, x, q, transpose);
                }
                // neither: the columns that are left have no answer
                for row in solution.chunks_exact_mut(q) {
                    for c in 0..q {
                        if !done_col[c] {
                            row[c] = f64::NAN;
                        }
                    }
                }
                break;
            }
            if done_col.iter().all(|&v| v) {
                break;
            }
            mixed.spent.fetch_add(done_col.iter().filter(|&&v| !v).count(), Relaxed);
            // each column of the residual (in `ax`) scaled to 1 before the f32 cast: late residuals
            // are far below the f32 range (1e-38) in absolute terms
            let mut rs = vec![0f64; q];
            for row in ax.chunks_exact(q) {
                for c in 0..q {
                    rs[c] = rs[c].max(row[c].abs());
                }
            }
            for i in 0..m {
                for c in 0..q {
                    d[i * q + c] = if done_col[c] || rs[c] == 0.0 {
                        0.0
                    } else {
                        (ax[i * q + c] / rs[c]) as f32
                    };
                }
            }
            c.symbolic.solve_row_major(
                factors,
                &mut d,
                q,
                transpose,
                self.settings.tuning.hand_kernel_columns,
                self.settings.threads.count(),
                &mut w32,
                &mut g32,
            );
            for (i, row) in solution.chunks_exact_mut(q).enumerate() {
                for c in 0..q {
                    row[c] += d[i * q + c] as f64 * rs[c];
                }
            }
        }
        x[..m * q].copy_from_slice(&solution);
    }

    /// x (m × nrhs, column-major) := B⁻¹ x or B⁻ᵀ x through the multifrontal factors.
    /// `unrefined`: one pass through the factors as they are (see `BtfLu::solve_columns`).
    pub(super) fn multifrontal_solve(
        &self,
        c: MultifrontalBlock<'a>,
        x: &mut [f64],
        nrhs: usize,
        transpose: bool,
        unrefined: bool,
    ) {
        let m = self.pattern.m;
        let mixed = match c.factors {
            Multifrontal::F64(factors) => {
                return self.solve_f64(c.symbolic, factors, x, nrhs, transpose);
            }
            Multifrontal::F32(factors) => {
                return self.solve_f32(c.symbolic, factors, x, nrhs, transpose);
            }
            Multifrontal::Mixed(mixed) => mixed,
        };
        if unrefined {
            return self.solve_f32(c.symbolic, &mixed.single, x, nrhs, transpose);
        }
        if let Some(factors) = self.f64_on_demand(c.symbolic, mixed, nrhs) {
            return self.solve_f64(c.symbolic, factors, x, nrhs, transpose);
        }
        // GMRES-IR (Carson & Higham): f64 GMRES preconditioned by the f32 factors,
        // one right-hand side at a time. Plain refinement with these factors
        // contracts slowly on LCA matrices and stalls far above the target on some
        // Monte Carlo draws; the Krylov iteration converges there.
        let b = x[..m * nrhs].to_vec();
        for col in 0..nrhs {
            let (b_col, x_col) = (&b[col * m..(col + 1) * m], &mut x[col * m..(col + 1) * m]);
            if self.gmres_refinement(c.symbolic, mixed, b_col, x_col, transpose) {
                continue;
            }
            // f32 factors too weak for this matrix: f64 factors from now on
            mixed.stalled.store(true, Relaxed);
            if let Some(factors) = self.f64_on_demand(c.symbolic, mixed, nrhs) {
                x[..m * nrhs].copy_from_slice(&b);
                return self.solve_f64(c.symbolic, factors, x, nrhs, transpose);
            }
            // neither: this column has no answer
            x_col.fill(f64::NAN);
        }
    }

    /// One pass through f32 factors, column-major.
    fn solve_f32(
        &self,
        symbolic: &MultifrontalSymbolic,
        factors: &MultifrontalFactors<f32>,
        x: &mut [f64],
        nrhs: usize,
        transpose: bool,
    ) {
        let m = self.pattern.m;
        let mut w32 = vec![0f32; m * nrhs];
        let mut g32 = vec![0f32; symbolic.max_front];
        let mut d: Vec<f32> = x[..m * nrhs].iter().map(|&v| v as f32).collect();
        symbolic.solve(factors, &mut d, nrhs, transpose, &mut w32, &mut g32);
        for (o, v) in x[..m * nrhs].iter_mut().zip(d) {
            *o = v as f64;
        }
    }

    /// Componentwise backward error of x for B x = b (or Bᵀ); r receives b − B x. On a
    /// dense block (one unit throughout) the normwise bound stands in for |B||x|, with
    /// `max_abs`, the largest |entry| of the block.
    fn componentwise_error(
        &self,
        max_abs: f64,
        x: &[f64],
        b: &[f64],
        r: &mut [f64],
        den: &mut [f64],
        transpose: bool,
    ) -> f64 {
        let m = self.pattern.m;
        self.matvec(x, r, transpose);
        if self.pattern.is_dense() {
            let x_norm = x.iter().fold(0f64, |a, v| a.max(v.abs()));
            let b_norm = b.iter().fold(0f64, |a, v| a.max(v.abs()));
            den.iter_mut().for_each(|v| *v = 0.01 * (max_abs * x_norm + b_norm));
        } else {
            for (dv, bv) in den.iter_mut().zip(b) {
                *dv = bv.abs();
            }
            self.abs_matvec(x, den, transpose);
        }
        let mut err = 0f64;
        for i in 0..m {
            r[i] = b[i] - r[i];
            err = err.max(equation_error(r[i], den[i]));
        }
        err
    }

    /// x := B⁻¹ b to componentwise backward error REFINE_TOLERANCE by right-preconditioned
    /// flexible GMRES in f64 with the f32 factors as preconditioner. False when it does
    /// not get below REFINE_ACCEPT, or leaves the range of f32.
    fn gmres_refinement(
        &self,
        symbolic: &MultifrontalSymbolic,
        mixed: &MixedFactors,
        b: &[f64],
        x: &mut [f64],
        transpose: bool,
    ) -> bool {
        const MAX_BASIS: usize = 12;
        let m = self.pattern.m;
        let mut w32 = vec![0f32; m];
        let mut g32 = vec![0f32; symbolic.max_front];
        let mut d = vec![0f32; m];
        let mut precondition = |v: &[f64], out: &mut [f64]| {
            // scale to the f32 range: residuals of late cycles are far below 1e-38 · ‖b‖
            let s = v.iter().fold(0f64, |a, x| a.max(x.abs()));
            if s == 0.0 {
                out.iter_mut().for_each(|o| *o = 0.0);
                return;
            }
            for (o, &x) in d.iter_mut().zip(v) {
                *o = (x / s) as f32;
            }
            symbolic.solve(&mixed.single, &mut d, 1, transpose, &mut w32, &mut g32);
            for (o, &x) in out.iter_mut().zip(d.iter()) {
                *o = x as f64 * s;
            }
        };
        let mut solution = vec![0f64; m];
        precondition(b, &mut solution);
        let mut r = vec![0f64; m];
        let mut den = vec![0f64; m];
        let mut error_of = |x: &[f64], r: &mut [f64]| {
            self.componentwise_error(mixed.max_abs, x, b, r, &mut den, transpose)
        };
        let mut err = error_of(&solution, &mut r);
        if err.is_infinite() {
            // beyond the range of f32, unless the right-hand side is the cause
            let finite = b.iter().all(|v| v.is_finite());
            if !finite {
                x[..m].copy_from_slice(&solution);
            }
            return !finite;
        }
        let mut passes = 0usize;
        for _ in 0..4 {
            if err <= REFINE_TOLERANCE {
                break;
            }
            let beta = r.iter().map(|v| v * v).sum::<f64>().sqrt();
            let mut v: Vec<Vec<f64>> = vec![r.iter().map(|x| x / beta).collect()];
            let mut z: Vec<Vec<f64>> = Vec::new();
            let mut least_squares = LeastSquares::new(MAX_BASIS);
            least_squares.start(beta);
            // reduction of the residual norm that would bring err to the tolerance
            let target = beta * (REFINE_TOLERANCE / err) * 0.05;
            let mut k = 0;
            while k < MAX_BASIS {
                let mut zk = vec![0f64; m];
                precondition(&v[k], &mut zk);
                passes += 1;
                let mut w = vec![0f64; m];
                self.matvec(&zk, &mut w, transpose);
                z.push(zk);
                let h_column = least_squares.column_mut(k);
                for (j, vj) in v.iter().enumerate() {
                    let hj = w.iter().zip(vj).map(|(a, b)| a * b).sum::<f64>();
                    h_column[j] = hj;
                    w.iter_mut().zip(vj).for_each(|(a, b)| *a -= hj * b);
                }
                let hn = w.iter().map(|x| x * x).sum::<f64>().sqrt();
                h_column[k + 1] = hn;
                // a zero on the diagonal of the triangle: the step brought no direction and
                // has no rotation, so it is not counted and the cycle ends with the steps
                // before it
                if least_squares.rotate_column(k) == 0.0 {
                    break;
                }
                k += 1;
                if least_squares.residual_estimate(k) <= target || hn == 0.0 {
                    break;
                }
                v.push(w.iter().map(|x| x / hn).collect());
            }
            // x += Z y, with the y that leaves the smallest residual
            let mut y = [0f64; MAX_BASIS];
            least_squares.solve(&mut y[..k]);
            for (yj, zj) in y[..k].iter().zip(&z) {
                solution.iter_mut().zip(zj).for_each(|(s, zv)| *s += yj * zv);
            }
            let prev = err;
            err = error_of(&solution, &mut r);
            if err > 0.5 * prev {
                // no longer improving: the attainable floor, or the factors are too weak
                break;
            }
        }
        mixed.spent.fetch_add(passes, Relaxed);
        if err <= REFINE_ACCEPT {
            x[..m].copy_from_slice(&solution);
            true
        } else {
            false
        }
    }
}
