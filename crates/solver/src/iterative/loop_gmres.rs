//! Restarted GMRES on one loop of the matrix, with the dense product of the BLAS its
//! orthogonalization uses.

use super::{
    GaussSeidelTriangle, GmresStats, LoopGmres, NumberedLoop, Preconditioner, SparseOperator,
};
use crate::least_squares::LeastSquares;
use crate::matrix::all_finite;
use crate::threads::Threads;
use std::os::raw::c_int;
use std::sync::Arc;

#[allow(unsafe_code)]
unsafe extern "C" {
    fn cblas_dgemv(
        o: c_int,
        ta: c_int,
        m: c_int,
        n: c_int,
        alpha: f64,
        a: *const f64,
        lda: c_int,
        x: *const f64,
        incx: c_int,
        beta: f64,
        y: *mut f64,
        incy: c_int,
    );
}
const COL_MAJOR: c_int = 102;
const NO_TRANS: c_int = 111;
const TRANS: c_int = 112;

/// y := alpha · V x + beta · y, or with Vᵀ when `trans`, for the n × k matrix stored by
/// columns at the start of `v`. The only call into BLAS of this module: it panics unless
/// the three arrays are as long as these sizes say.
#[allow(clippy::too_many_arguments, unsafe_code)]
fn gemv(
    trans: bool,
    n: usize,
    k: usize,
    alpha: f64,
    v: &[f64],
    x: &[f64],
    beta: f64,
    y: &mut [f64],
) {
    if n == 0 || k == 0 {
        return; // as BLAS: nothing is read or written
    }
    let (lx, ly) = if trans { (n, k) } else { (k, n) };
    let fits = n <= c_int::MAX as usize && k <= c_int::MAX as usize;
    assert!(
        fits && v.len() >= n * k && x.len() >= lx && y.len() >= ly,
        "gemv: a {n} x {k} matrix in {}, x of {}, y of {}",
        v.len(),
        x.len(),
        y.len()
    );
    // SAFETY: BLAS reads n·k entries of `v` and `lx` of `x` and writes `ly` of `y` (checked above)
    unsafe {
        cblas_dgemv(
            COL_MAJOR,
            if trans { TRANS } else { NO_TRANS },
            n as c_int,
            k as c_int,
            alpha,
            v.as_ptr(),
            n as c_int,
            x.as_ptr(),
            1,
            beta,
            y.as_mut_ptr(),
            1,
        )
    }
}

/// Whether a GMRES cycle with m vectors in its basis, for n rows, has arrays an allocation
/// can hold: the basis, n·(m + 1) values, and the Hessenberg matrix, (m + 1)·m. Rust caps
/// one allocation at `isize::MAX` bytes (`Vec` panics above it).
fn basis_fits(n: usize, m: usize) -> bool {
    let fits = |count: Option<usize>| {
        count
            .and_then(|c| c.checked_mul(std::mem::size_of::<f64>()))
            .is_some_and(|bytes| bytes <= isize::MAX as usize)
    };
    let m1 = m.checked_add(1);
    fits(m1.and_then(|k| k.checked_mul(n))) && fits(m1.and_then(|k| k.checked_mul(m)))
}

impl LoopGmres {
    /// The loop `numbered`, whose entries are numbered in `block_row`, for op(A) = Aᵀ when
    /// `transpose`, with `preconditioner`.
    pub(super) fn new(
        numbered: NumberedLoop,
        block_row: &Arc<Vec<u32>>,
        transpose: bool,
        preconditioner: Preconditioner,
        diagonal_entry: &[u32],
    ) -> LoopGmres {
        let NumberedLoop { rows, supply_order, entry_range, own_entries } = numbered;
        let closed = own_entries
            == entry_range.iter().map(|range| (range[1] - range[0]) as usize).sum::<usize>();
        let op =
            SparseOperator { entry_range, block_row: Arc::clone(block_row), gather: transpose };
        // `Auto` is the rule on the loop's own entries: the average of the whole matrix says
        // nothing of the loop
        let gauss_seidel =
            preconditioner.resolve(own_entries, rows.len()) == Preconditioner::BtfGaussSeidel;
        let triangle = gauss_seidel.then(|| GaussSeidelTriangle::new(&op, supply_order));
        let diagonal_entry = rows.iter().map(|&j| diagonal_entry[j as usize]).collect();
        let n = rows.len();
        LoopGmres {
            rows,
            closed,
            chunks: vec![(0, n)],
            threads: Threads::one(),
            op,
            gauss_seidel: triangle,
            diagonal_entry,
        }
    }
}

/// The products a cycle of GMRES may make without halving its residual estimate, and the
/// solve without halving its backward error (measured after each cycle or sweep), before
/// the loop is handed to the factorization: a bound on what a decline costs, chosen by
/// measurement, not a property of a database. While the Krylov space reaches the supply
/// chain behind the demand, the estimate can sit for a while. The window is longer than the
/// longest such wait seen in solves that converge, on large process databases and
/// input-output tables. A longer one costs more on a loop GMRES cannot solve. There a cycle
/// that does not halve its estimate ends after W + 1 products, and the solve declines at
/// the first measure whose error has not halved against the last measure made W or more
/// products earlier. A cycle can end early at its target and a sweep adds a measure, so the
/// error can keep halving against such a measure for longer: the only bound is
/// `max_matvecs`. `tests/stopping_rule.rs` holds both sides: a plateau that has to
/// converge, and a loop that has to be declined. `GmresPlan::solve` says which solves
/// that would converge the rule declines.
const STAGNATION_WINDOW: usize = 32;

impl LoopGmres {
    /// GMRES on the loop, for the values `vals` of the whole matrix; `b` and `x` are the
    /// loop's, in the order of its rows.
    pub(super) fn solve(
        &mut self,
        vals: &[f64],
        b: &[f64],
        x: &mut [f64],
        tol: f64,
        restart: usize,
        max_matvecs: usize,
    ) -> GmresStats {
        if self.chunks.len() > 1 {
            // (one `install` per product: from a thread of another pool, the whole solve
            // moves to a plain thread once, instead of each product, see `Threads::call`)
            let threads = self.threads.clone();
            return threads.call(|| self.solve_here(vals, b, x, tol, restart, max_matvecs));
        }
        self.solve_here(vals, b, x, tol, restart, max_matvecs)
    }

    /// `solve` on the calling thread.
    fn solve_here(
        &mut self,
        vals: &[f64],
        b: &[f64],
        x: &mut [f64],
        tol: f64,
        restart: usize,
        max_matvecs: usize,
    ) -> GmresStats {
        // (the vectors of a product have one element more than the block has rows, see
        // `SparseOperator`)
        let mut x_and_outside = Vec::with_capacity(x.len() + 1);
        x_and_outside.extend_from_slice(x);
        x_and_outside.push(0.0);
        let stats = self.gmres(vals, b, &mut x_and_outside, tol, restart, max_matvecs);
        x.copy_from_slice(&x_and_outside[..x.len()]);
        stats
    }

    /// The GMRES iteration of `solve_here`: `x` has one element more than the block has
    /// rows, a zero, for the products; so have the vectors here that a product reads or
    /// writes.
    fn gmres(
        &mut self,
        vals: &[f64],
        b: &[f64],
        x: &mut [f64],
        tol: f64,
        restart: usize,
        max_matvecs: usize,
    ) -> GmresStats {
        let n = self.rows.len();
        let decline = |matvecs| GmresStats {
            matvecs,
            backward_error: f64::INFINITY,
            converged: false,
            loops: 1,
        };
        // m vectors in the basis: a cycle never makes more than `max_matvecs` products, so a
        // longer one would not be used. A basis or Hessenberg matrix larger than an
        // allocation can be is declined before anything is allocated.
        let m = restart.min(max_matvecs).max(2);
        if !basis_fits(n, m) {
            return decline(0);
        }
        let inverse_diagonal: Vec<f64> =
            self.diagonal_entry.iter().map(|&p| 1.0 / vals[p as usize]).collect();
        if inverse_diagonal.iter().any(|d| *d == 0.0 || !d.is_finite()) {
            return decline(0);
        }
        if let Some(triangle) = self.gauss_seidel.as_mut() {
            triangle.fill(vals);
        }
        let (op, gauss_seidel, chunks) = (&self.op, &self.gauss_seidel, &self.chunks);
        // (several parts only with several threads)
        let pool = if chunks.len() > 1 { self.threads.pool() } else { None };
        let apply_preconditioner = |v: &[f64], out: &mut [f64]| match gauss_seidel {
            None => out.iter_mut().zip(v).zip(&inverse_diagonal).for_each(|((o, v), d)| *o = v * d),
            Some(t) => t.solve(v, out),
        };
        let mut zk = vec![0f64; n + 1];
        // |op(A)||x| + |b| of each row: the denominator of the error
        let mut magnitude = vec![0f64; n + 1];
        let b_norm = b.iter().fold(0f64, |s, v| s.max(v.abs()));
        // the basis grows as needed, so a fast convergence touches little memory
        let mut basis: Vec<f64> = Vec::with_capacity(n * (m + 1));
        let (mut r, mut w, mut z) = (vec![0f64; n + 1], vec![0f64; n + 1], vec![0f64; n]);
        let mut projections = vec![0f64; m + 1];
        let mut used = 0usize;
        // the products made and the error at each measure so far
        let mut measures: Vec<(usize, f64)> = Vec::new();
        loop {
            // the residual and |op(A)||x|, in one walk over the loop's entries
            op.apply::<true>(vals, x, &mut r, &mut magnitude, chunks, pool);
            for i in 0..n {
                r[i] = b[i] - r[i];
            }
            // the componentwise backward error (Oettli–Prager) of the loop's system, as
            // `Csc::componentwise_backward_error` measures it on a matrix that is the loop:
            // max_i |r_i| / (|op(A)||x| + |b|)_i, every row against its own terms, rows
            // whose terms are all below BACKWARD_ERROR_UNDERFLOW left out. (A floor relative to ‖x‖∞
            // would hide the residual of every row whose x is small against the largest.)
            let mut backward_error = 0f64;
            for i in 0..n {
                let den = magnitude[i] + b[i].abs();
                if r[i] != 0.0 && den > crate::matrix::BACKWARD_ERROR_UNDERFLOW {
                    backward_error = backward_error.max(r[i].abs() / den);
                }
            }
            let finite = all_finite(&x[..n]) && all_finite(&r[..n]);
            if !finite {
                return GmresStats {
                    matvecs: used,
                    backward_error: f64::INFINITY,
                    converged: false,
                    loops: 1,
                };
            }
            if backward_error <= tol.max(crate::matrix::BACKWARD_ERROR_TARGET) {
                return GmresStats { matvecs: used, backward_error, converged: true, loops: 1 };
            }
            // the error has not halved since a measure STAGNATION_WINDOW products or more
            // before (the halving of UMFPACK's and LAPACK's refinement, over the window):
            // the accuracy GMRES can reach is above the threshold, and the caller
            // factorizes. A row the iteration has not reached yet, beside one it has,
            // measures 1: a demand that reaches part of the loop only after more products
            // than the window is declined too (see `GmresPlan::solve`)
            let stalled = measures
                .iter()
                .rev()
                .find(|&&(at, _)| at + STAGNATION_WINDOW <= used)
                .is_some_and(|&(_, earlier)| backward_error > 0.5 * earlier);
            if stalled {
                return GmresStats { matvecs: used, backward_error, converged: false, loops: 1 };
            }
            measures.push((used, backward_error));
            if used >= max_matvecs || !backward_error.is_finite() {
                return GmresStats { matvecs: used, backward_error, converged: false, loops: 1 };
            }
            let beta = r[..n].iter().map(|v| v * v).sum::<f64>().sqrt();
            // inner target: relative residual tol·‖b‖, then the componentwise check above
            // decides; a cycle that ends short of it restarts from the new x
            let target = 0.5 * tol * b_norm;
            // the residual norm is at the target already, and the error is not: what is
            // left is in rows of small terms, which the norm does not see, and a cycle
            // would end after one product. One sweep of the preconditioner, x += M⁻¹ r,
            // counted as a product: Jacobi and Gauss–Seidel work row by row, each row on
            // its own terms
            if beta <= target {
                apply_preconditioner(&r[..n], &mut zk);
                for i in 0..n {
                    x[i] += zk[i];
                }
                used += 1;
                continue;
            }
            basis.clear();
            basis.extend(r[..n].iter().map(|v| v / beta));
            // (beta, z, w and h keep the names of Saad, Iterative Methods for Sparse Linear
            // Systems, 2nd ed., 2003, chapters 6 and 9. A new least-squares problem for each
            // cycle: the orthogonalization adds its coefficients to columns of zeros)
            let mut least_squares = LeastSquares::new(m);
            least_squares.start(beta);
            let mut krylov_dimension = 0;
            let mut residual_estimates: Vec<f64> = Vec::with_capacity(m);
            for k in 0..m {
                apply_preconditioner(&basis[k * n..(k + 1) * n], &mut zk);
                op.apply::<false>(vals, &zk, &mut w, &mut [], chunks, pool);
                used += 1;
                let h_column = least_squares.column_mut(k);
                for _ in 0..2 {
                    gemv(true, n, k + 1, 1.0, &basis, &w, 0.0, &mut projections);
                    gemv(false, n, k + 1, -1.0, &basis, &projections, 1.0, &mut w);
                    for i in 0..=k {
                        h_column[i] += projections[i];
                    }
                }
                let hn = w[..n].iter().map(|t| t * t).sum::<f64>().sqrt();
                h_column[k + 1] = hn;
                // ‖w‖ before the orthogonalization, from its coefficients (the basis is
                // orthonormal): no extra pass over w
                let w_norm_before =
                    (h_column[..=k].iter().map(|t| t * t).sum::<f64>() + hn * hn).sqrt();
                let d = least_squares.rotate_column(k);
                // Breakdown: the new direction vanished to rounding level against the basis
                // and so did its diagonal entry, so the operator is numerically singular on
                // the Krylov space. Whether rounding leaves an exact zero here (and a
                // non-finite update) or a tiny pivot (and an update of 1e16 times a null
                // vector, which passes the componentwise test) depends on the BLAS: both
                // are a failure, and the factorization reports the singularity.
                if !(d > 1e-13 * w_norm_before) {
                    return decline(used);
                }
                krylov_dimension = k + 1;
                let estimate = least_squares.residual_estimate(krylov_dimension);
                residual_estimates.push(estimate);
                // end the cycle at the target, or when the estimate did not halve over the
                // last STAGNATION_WINDOW products: the test after the cycle then accepts the
                // iterate or, if the whole cycle did not halve the error, declines
                let stagnant = k >= STAGNATION_WINDOW
                    && estimate > 0.5 * residual_estimates[k - STAGNATION_WINDOW];
                if estimate <= target || hn == 0.0 || used >= max_matvecs || stagnant {
                    break;
                }
                basis.extend(w[..n].iter().map(|v| v / hn));
            }
            let mut y = vec![0f64; krylov_dimension];
            least_squares.solve(&mut y);
            gemv(false, n, krylov_dimension, 1.0, &basis, &y, 0.0, &mut z);
            apply_preconditioner(&z, &mut zk);
            for i in 0..n {
                x[i] += zk[i];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::gemv;

    #[test]
    #[should_panic(expected = "gemv")]
    fn gemv_refuses_a_matrix_larger_than_its_array() {
        let (v, x, mut y) = ([1.0; 5], [1.0; 2], [0.0; 3]);
        gemv(false, 3, 2, 1.0, &v, &x, 0.0, &mut y);
    }

    #[test]
    #[should_panic(expected = "gemv")]
    fn gemv_refuses_a_result_shorter_than_the_rows() {
        let (v, x, mut y) = ([1.0; 6], [1.0; 2], [0.0; 2]);
        gemv(false, 3, 2, 1.0, &v, &x, 0.0, &mut y);
    }

    #[test]
    fn gemv_multiplies_by_the_matrix_and_by_its_transpose() {
        // V = [1 4; 2 5; 3 6] by columns, in an array with room for a third column
        let v = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 0.0, 0.0];
        let mut y = [1.0; 3];
        gemv(false, 3, 2, 2.0, &v, &[1.0, -1.0], 1.0, &mut y);
        assert_eq!(y, [-5.0, -5.0, -5.0]);
        let mut t = [0.0; 2];
        gemv(true, 3, 2, 1.0, &v, &[1.0, 1.0, 1.0], 0.0, &mut t);
        assert_eq!(t, [6.0, 15.0]);
    }
}
