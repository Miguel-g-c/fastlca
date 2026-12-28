//! The eliminations of the pivot block of a front: the loop for small fronts, and the
//! recursive LU without and with pivoting for large ones.

use super::blas::Real;
use crate::profile::{self, Stage};
use std::os::raw::c_int;

/// Recursive (Toledo-style) LU with partial pivoting of an m×n panel (m ≥ n):
/// split the columns in halves, so almost all flops land in a few large GEMMs.
/// `ipiv` is 1-based and local to the panel, like LAPACK's.
/// With the feature `profile` the time of its four stages is counted (`Stage::Lu*`).
pub fn recursive_lu<T: Real>(
    m: usize,
    n: usize,
    a: &mut [T],
    lda: usize,
    ipiv: &mut [c_int],
    base: usize,
) -> i32 {
    if n <= base {
        return profile::time(Stage::LuBase, || T::getrf_mn(m, n, a, lda, ipiv));
    }
    let n1 = (n / 2).next_multiple_of(32).min(n - 1);
    let n2 = n - n1;
    let info = recursive_lu(m, n1, a, lda, &mut ipiv[..n1], base);
    if info != 0 {
        // (the right half is not factorized: its pivots say "no swap", so that `ipiv` is
        // a row permutation also after a failure)
        for (t, p) in ipiv[n1..].iter_mut().enumerate() {
            *p = (n1 + t) as c_int + 1;
        }
        return info;
    }
    // swaps of the left half on the right half
    profile::time(Stage::LuSwaps, || swap_rows(a, lda, n1..n, 0, &ipiv[..n1], m));
    {
        let (left, right) = a.split_at_mut(n1 * lda);
        profile::time(Stage::LuTrsm, || {
            T::trsm(true, false, false, true, n1, n2, left, lda, right, lda)
        });
        if m > n1 {
            let mut u12 = vec![T::default(); n1 * n2];
            for c in 0..n2 {
                u12[c * n1..(c + 1) * n1].copy_from_slice(&right[c * lda..c * lda + n1]);
            }
            profile::time(Stage::LuGemm, || {
                T::gemm(
                    false,
                    false,
                    m - n1,
                    n2,
                    n1,
                    -1.0,
                    &left[n1..],
                    lda,
                    &u12,
                    n1,
                    1.0,
                    &mut right[n1..],
                    lda,
                )
            });
        }
    }
    let info = recursive_lu(m - n1, n2, &mut a[n1 * lda + n1..], lda, &mut ipiv[n1..], base);
    for p in ipiv[n1..].iter_mut() {
        *p += n1 as c_int;
    }
    // swaps of the right half on the left half
    profile::time(Stage::LuSwaps, || swap_rows(a, lda, 0..n1, n1, &ipiv[n1..], m));
    if info != 0 {
        return info + n1 as i32;
    }
    0
}

/// LU without pivoting of the square n×n block (lda), recursive so that the work is
/// two triangular solves and one GEMM per level. Technology matrices of a productive
/// economy are column diagonally dominant after unit scaling (Hawkins–Simon), so
/// Gaussian elimination without pivoting is stable on them; a pivot below
/// `tiny` · (largest entry seen in its column) is refused (returns false) and the caller
/// falls back to partial pivoting.
pub fn recursive_lu_no_pivoting<T: Real>(
    n: usize,
    a: &mut [T],
    lda: usize,
    base: usize,
    tiny: f64,
    d0: &[f64],
) -> bool {
    if n <= base {
        for j in 0..n {
            let colmax = (j..n).map(|i| a[j * lda + i].to_f64().abs()).fold(0f64, f64::max);
            let piv = a[j * lda + j];
            let pv = piv.to_f64();
            // small against its column *and* its row: a change of unit of some products
            // (a row scaling) must not turn a sound diagonal pivot into a refused one
            // ... and against the entry the matrix had there (d0): that ratio is the same in
            // any units of rows and columns, so the pivot is given up only when it has
            // canceled to rounding level
            let small = !(pv.abs() > tiny * colmax) && !(pv.abs() > tiny * d0[j]) && {
                let rowmax = (j..n).map(|c| a[c * lda + j].to_f64().abs()).fold(0f64, f64::max);
                !(pv.abs() > tiny * rowmax)
            };
            if small || pv == 0.0 || !pv.is_finite() {
                profile::note(|| {
                    format!(
                        "nopiv refused at col {j}/{n}: |piv|={:.3e} colmax={:.3e}",
                        pv.abs(),
                        colmax
                    )
                });
                return false;
            }
            let inv = T::from_f64(1.0 / pv);
            for i in j + 1..n {
                a[j * lda + i] = a[j * lda + i] * inv;
            }
            for c in j + 1..n {
                let u = a[c * lda + j];
                if u == T::default() {
                    continue;
                }
                for i in j + 1..n {
                    let l = a[j * lda + i];
                    a[c * lda + i] -= l * u;
                }
            }
        }
        return true;
    }
    let n1 = (n / 2).next_multiple_of(32).min(n - 1);
    let n2 = n - n1;
    if !recursive_lu_no_pivoting(n1, a, lda, base, tiny, &d0[..n1]) {
        return false;
    }
    {
        let (left, right) = a.split_at_mut(n1 * lda);
        // U12 = L11⁻¹ A12
        T::trsm(true, false, false, true, n1, n2, left, lda, right, lda);
        // L21 = A21 U11⁻¹ (U11 is read from `left`, L21 is written in `left` below it)
        let mut u11 = vec![T::default(); n1 * n1];
        for j in 0..n1 {
            u11[j * n1..j * n1 + j + 1].copy_from_slice(&left[j * lda..j * lda + j + 1]);
        }
        T::trsm(false, true, false, false, n2, n1, &u11, n1, &mut left[n1..], lda);
        // the leaves only saw their own rows: a multiplier below them that is not a
        // number (0/0, ∞·0) is refused. (No bound on its size: growth is what the check
        // of solves is for.)
        for j in 0..n1 {
            if let Some(v) = left[j * lda + n1..j * lda + n].iter().find(|v| v.to_f64().is_nan()) {
                profile::note(|| {
                    format!("nopiv refused: multiplier {:.3e} in L21 (n={n})", v.to_f64())
                });
                return false;
            }
        }
        // A22 -= L21 U12
        let mut u12 = vec![T::default(); n1 * n2];
        for c in 0..n2 {
            u12[c * n1..(c + 1) * n1].copy_from_slice(&right[c * lda..c * lda + n1]);
        }
        T::gemm(
            false,
            false,
            n2,
            n2,
            n1,
            -1.0,
            &left[n1..],
            lda,
            &u12,
            n1,
            1.0,
            &mut right[n1..],
            lda,
        );
    }
    recursive_lu_no_pivoting(n2, &mut a[n1 * lda + n1..], lda, base, tiny, &d0[n1..])
}

/// Apply 1-based pivots `piv` (row `off + t` <-> row `piv[t]-1`) to columns `cols`.
fn swap_rows<T: Real>(
    a: &mut [T],
    lda: usize,
    cols: std::ops::Range<usize>,
    off: usize,
    piv: &[c_int],
    m: usize,
) {
    if piv.iter().enumerate().all(|(t, &q)| q as usize - 1 == off + t) {
        return;
    }
    for c in cols {
        let col = &mut a[c * lda..c * lda + m];
        for (t, &q) in piv.iter().enumerate() {
            let pr = q as usize - 1;
            if pr != off + t {
                col.swap(off + t, pr);
            }
        }
    }
}

/// Right-looking elimination of the first k columns of an r×r front (column-major),
/// partial pivoting among the first k rows, row swaps applied to whole rows. On exit:
/// L (unit) below the diagonal of columns 0..k, U in rows 0..k, and the Schur complement
/// in the trailing (r−k)×(r−k) block. Returns LAPACK-style info (0, or 1-based zero pivot).
///
/// The pivot is the diagonal unless it is below `NO_PIVOTING_TINY` of the largest candidate in
/// its column, of the entry the matrix had there (`d0`) and of the largest entry of its
/// row. Technology matrices are M-matrix-like (a dominant reference product on the
/// diagonal, inputs off it), and for those elimination on the diagonal is componentwise
/// accurate while any pivoting away from it is not: partial pivoting leaves small entries
/// of a solution wrong far above rounding level, diagonal pivots do not. So the diagonal
/// is given up only when it has canceled to rounding level.
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub(super) fn small_front_lu<T: Real>(
    k: usize,
    r: usize,
    f: &mut [T],
    ipiv: &mut [c_int],
    d0: &[f64],
) -> i32 {
    let dtol = NO_PIVOTING_TINY;
    let z = T::default();
    for j in 0..k {
        let mut p = j;
        let mut best = f[j * r + j].to_f64().abs();
        for i in j + 1..k {
            let v = f[j * r + i].to_f64().abs();
            if v > best {
                best = v;
                p = i;
            }
        }
        // the diagonal unless it is negligible against the best candidate
        let dj = f[j * r + j].to_f64().abs();
        if dj >= dtol * best || (dj > 0.0 && dj >= dtol * d0[j]) {
            p = j;
        } else if dj > 0.0 {
            // also keep it when it is not small in its own row (see recursive_lu_no_pivoting)
            let rowmax = (j..r).map(|c| f[c * r + j].to_f64().abs()).fold(0f64, f64::max);
            if dj >= dtol * rowmax {
                p = j;
            }
        }
        ipiv[j] = p as c_int + 1;
        if !(best > 0.0) {
            for (t, q) in ipiv.iter_mut().enumerate().skip(j + 1) {
                *q = t as c_int + 1;
            }
            return j as i32 + 1;
        }
        if p != j {
            for c in 0..r {
                f.swap(c * r + j, c * r + p);
            }
        }
        let inv = T::from_f64(1.0 / f[j * r + j].to_f64());
        let (head, tail) = f.split_at_mut((j + 1) * r);
        let lcol = &mut head[j * r + j + 1..j * r + r];
        for v in lcol.iter_mut() {
            *v = *v * inv;
        }
        for col in tail.chunks_exact_mut(r) {
            let u = col[j];
            if u != z {
                for (d, &l) in col[j + 1..].iter_mut().zip(lcol.iter()) {
                    *d -= l * u;
                }
            }
        }
    }
    0
}

/// Relative pivot size below which LU without pivoting is refused.
pub(super) const NO_PIVOTING_TINY: f64 = 1e-13;

#[cfg(test)]
mod tests {
    /// The blocked LU that stops at a zero pivot still leaves a row of the block as the
    /// pivot of every column: its caller applies the swaps of a block it then refuses.
    #[test]
    fn recursive_lu_leaves_a_swap_for_every_column_when_it_stops_at_a_zero_pivot() {
        // 96 columns in blocks of 32: column 5 is zero, so the first block of the left
        // half stops and the right half is never factorized
        let n = 96;
        let mut a: Vec<f64> = (0..n * n)
            .map(|i| {
                ((i * 7919 % 101) as f64 - 50.0) / 50.0 + if i % (n + 1) == 0 { 4.0 } else { 0.0 }
            })
            .collect();
        a[5 * n..6 * n].fill(0.0);
        let mut ipiv = vec![0; n];
        let info = super::recursive_lu(n, n, &mut a, n, &mut ipiv, 32);
        assert!(info != 0, "a zero column and no zero pivot");
        let unset: Vec<usize> =
            (0..n).filter(|&t| !(ipiv[t] as usize > t && ipiv[t] as usize <= n)).collect();
        assert!(
            unset.is_empty(),
            "info {info}: {} pivots are no row of the block, the first at {}",
            unset.len(),
            unset[0]
        );
    }
}
