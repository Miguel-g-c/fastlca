//! The plan: made once per pattern from the strongly connected blocks of the matrix, and
//! the solve that goes through them in supply-chain order, a division for a single row and
//! a GMRES for a loop.

use super::operator::number_loop;
use super::{Block, GmresPlan, GmresStats, LoopGmres, NumberedLoop, Pattern, Preconditioner};
use crate::error::Error;
use crate::matrix::{Csc, all_finite};
use crate::threads::Threads;
use std::os::raw::c_int;
use std::sync::Arc;

/// Aᵀ x = b: subtracts from the right-hand side of the block `block` (rows `rows`) the
/// contribution of the blocks solved before it, the entries of its columns in their rows.
fn subtract_solved_blocks(
    a: &crate::matrix::CscRef,
    block_of_row: &[u32],
    block: u32,
    rows: &[u32],
    rhs: &mut [f64],
    x: &[f64],
) {
    for &j in rows {
        let j = j as usize;
        let mut v = rhs[j];
        for p in a.colptr[j]..a.colptr[j + 1] {
            let i = a.rowidx[p];
            if block_of_row[i] != block {
                v -= a.values[p] * x[i];
            }
        }
        rhs[j] = v;
    }
}

/// A x = b: subtracts the solution of the block `block` (rows `rows`), just solved, from
/// the right-hand side of the blocks before it, through the entries of its columns in their
/// rows.
fn push_to_unsolved_blocks(
    a: &crate::matrix::CscRef,
    block_of_row: &[u32],
    block: u32,
    rows: &[u32],
    rhs: &mut [f64],
    x: &[f64],
) {
    for &j in rows {
        let j = j as usize;
        let xj = x[j];
        if xj != 0.0 {
            for p in a.colptr[j]..a.colptr[j + 1] {
                let i = a.rowidx[p];
                if block_of_row[i] != block {
                    rhs[i] -= a.values[p] * xj;
                }
            }
        }
    }
}

impl GmresPlan {
    /// `solve_values` for a caller that made its checks: `vals` are values of the plan's
    /// pattern, `b` and `x` hold n values, and `vals` and `b` are finite unless the
    /// caller's options turned the scan off (a NaN or an infinity then makes the solve
    /// decline, without a panic). The demand is solved at a size of about 1.
    pub(crate) fn solve_prechecked(
        &mut self,
        vals: &[f64],
        b: &[f64],
        x: &mut [f64],
        tol: f64,
        restart: usize,
        max_matvecs: usize,
    ) -> GmresStats {
        let scale = crate::matrix::power_of_two_scale(b);
        if scale == 1.0 {
            return self.solve_blocks(vals, b, x, tol, restart, max_matvecs);
        }
        let b: Vec<f64> = b.iter().map(|v| v / scale).collect();
        x.iter_mut().for_each(|v| *v /= scale);
        let mut stats = self.solve_blocks(vals, &b, x, tol, restart, max_matvecs);
        x.iter_mut().for_each(|v| *v *= scale);
        // (a solution can be beyond the range of f64 for this demand)
        if stats.converged && !crate::matrix::all_finite(x) {
            stats.converged = false;
            stats.backward_error = f64::INFINITY;
        }
        stats
    }

    /// The blocks of the matrix, solved in supply-chain order (see [`GmresPlan`]).
    fn solve_blocks(
        &mut self,
        vals: &[f64],
        b: &[f64],
        x: &mut [f64],
        tol: f64,
        restart: usize,
        max_matvecs: usize,
    ) -> GmresStats {
        // (the callers checked the values and the vectors)
        assert!(
            vals.len() == self.nnz && b.len() == self.n && x.len() == self.n,
            "GmresPlan: different sizes"
        );
        // the whole matrix: the shared pattern with these values
        let pattern = Arc::clone(&self.pattern);
        let a = crate::matrix::CscRef {
            n: x.len(),
            colptr: &pattern.colptr,
            rowidx: &pattern.rowidx,
            values: vals,
        };
        let transpose = self.transpose;
        // a decline with no backward error to report: a pivot of a row in no loop, or a
        // value of x that is not finite
        let declined = |loop_stats: GmresStats| GmresStats {
            backward_error: f64::INFINITY,
            converged: false,
            ..loop_stats
        };
        let mut rhs = b.to_vec();
        let mut stats = GmresStats { matvecs: 0, backward_error: 0.0, converged: true, loops: 0 };
        let (mut loop_rhs, mut loop_x): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
        let count = self.blocks.len();
        for k in 0..count {
            let index = if transpose { k } else { count - 1 - k };
            let block = index as u32;
            let (block_of_row, diagonal_entry) = (&self.block_of_row[..], &self.diagonal_entry[..]);
            match &mut self.blocks[index] {
                Block::Single(row) => {
                    let rows = std::slice::from_ref(row);
                    let j = *row as usize;
                    if transpose {
                        subtract_solved_blocks(&a, block_of_row, block, rows, &mut rhs, x);
                    }
                    let d = vals[diagonal_entry[j] as usize];
                    if d == 0.0 || !d.is_finite() {
                        return declined(stats);
                    }
                    x[j] = rhs[j] / d;
                    if !transpose {
                        push_to_unsolved_blocks(&a, block_of_row, block, rows, &mut rhs, x);
                    }
                }
                Block::Loop(loop_gmres) => {
                    // (a loop that no entry of its columns leaves: nothing to subtract or
                    // to push)
                    let open = !loop_gmres.closed;
                    if transpose && open {
                        subtract_solved_blocks(
                            &a,
                            block_of_row,
                            block,
                            &loop_gmres.rows,
                            &mut rhs,
                            x,
                        );
                    }
                    // its own GMRES, skipped when its right-hand side is zero
                    loop_rhs.clear();
                    loop_rhs.extend(loop_gmres.rows.iter().map(|&i| rhs[i as usize]));
                    loop_x.clear();
                    loop_x.extend(loop_gmres.rows.iter().map(|&i| x[i as usize]));
                    if loop_rhs.iter().all(|&v| v == 0.0) {
                        loop_x.iter_mut().for_each(|v| *v = 0.0);
                    } else {
                        let loop_stats = loop_gmres.solve(
                            vals,
                            &loop_rhs,
                            &mut loop_x,
                            tol,
                            restart,
                            max_matvecs,
                        );
                        stats.loops += loop_stats.loops;
                        stats.matvecs += loop_stats.matvecs;
                        stats.backward_error = stats.backward_error.max(loop_stats.backward_error);
                        if !loop_stats.converged {
                            // the value the loop reached (infinity if it had none)
                            return GmresStats { converged: false, ..stats };
                        }
                    }
                    for (&i, &v) in loop_gmres.rows.iter().zip(&loop_x) {
                        x[i as usize] = v;
                    }
                    if !transpose && open {
                        push_to_unsolved_blocks(
                            &a,
                            block_of_row,
                            block,
                            &loop_gmres.rows,
                            &mut rhs,
                            x,
                        );
                    }
                }
            }
        }
        // the loops converged, but the substitution around them can still overflow
        if !all_finite(x) {
            return declined(stats);
        }
        stats
    }
}

/// Whether the plan can index `a`: entries by `u32`, rows by the `c_int` of BLAS.
fn indexable(a: &Csc) -> bool {
    a.nnz() < u32::MAX as usize && a.n <= c_int::MAX as usize
}

/// Where the diagonal entry of each column is among the entries of `a`, or the first
/// column that has none.
fn diagonal_entries(a: &Csc) -> Result<Vec<u32>, usize> {
    let mut diagonal_entry = vec![u32::MAX; a.n];
    for j in 0..a.n {
        for p in a.colptr[j]..a.colptr[j + 1] {
            if a.rowidx[p] == j {
                diagonal_entry[j] = p as u32;
            }
        }
    }
    match diagonal_entry.iter().position(|&p| p == u32::MAX) {
        Some(column) => Err(column),
        None => Ok(diagonal_entry),
    }
}

impl GmresPlan {
    /// The plan of GMRES for the sparsity pattern of `a`, to solve op(A) x = b with
    /// op(A) = Aᵀ when `transpose`, preconditioned by `preconditioner`
    /// ([`Preconditioner::Auto`] picks it for each loop from the loop's entries per
    /// column). It keeps the pattern (shared with its clones) and solves for any matrix
    /// with it.
    ///
    /// The plan holds the strongly connected blocks of the supply graph in supply-chain
    /// order. A block of one row is a division; every cycle of two rows or more is a loop
    /// with a GMRES of its own, whatever its size: most LCA matrices have one big loop and
    /// many small cycles, a matrix of two databases whose loops are not joined both ways (a
    /// process database with an input-output table, with no links or links one way) a big
    /// loop for each, and links both ways make one loop of the two. `Jacobi` or
    /// `BtfGaussSeidel` given explicitly is used for every loop. A matrix without cycles
    /// needs no GMRES at all.
    ///
    /// The plan reads the values where they are: it keeps, besides the pattern, one
    /// 32-bit row number per entry and, for Gauss–Seidel, the triangular half of each loop
    /// (indices, and a copy of its values per solve). That is about 12 bytes per entry of
    /// the matrix (the pattern, 8, and the row numbers, 4), and more with Gauss–Seidel. A
    /// clone shares the pattern and the row numbers, and copies the rest.
    ///
    /// # Errors
    ///
    /// [`Error::MissingDiagonal`] when a column stores no entry on its diagonal, and
    /// [`Error::Malformed`] for a matrix of more than 2³¹ − 1 rows or of 2³² − 1 entries or
    /// more (the plan indexes them with 32 bits).
    pub fn new(
        a: &Csc,
        transpose: bool,
        preconditioner: Preconditioner,
    ) -> Result<GmresPlan, Error> {
        if !indexable(a) {
            return Err(Error::Malformed(format!(
                "GMRES takes at most {} rows and fewer than {} entries: this matrix has {} rows and {} entries",
                c_int::MAX,
                u32::MAX,
                a.n,
                a.nnz()
            )));
        }
        let diagonal_entry =
            diagonal_entries(a).map_err(|column| Error::MissingDiagonal { column })?;
        let pattern = Arc::new(Pattern { colptr: a.colptr.clone(), rowidx: a.rowidx.clone() });
        let n = a.n;
        let components = crate::block_triangular::scc_blocks(a.view());
        let mut block_of_row = vec![0u32; n];
        for (block, component) in components.iter().enumerate() {
            component.iter().for_each(|&i| block_of_row[i] = block as u32);
        }
        // the number of each row in its loop, while that loop is numbered (`number_loop`)
        let mut number_in_block = vec![u32::MAX; n];
        let mut block_row = vec![0u32; a.nnz()];
        let numbered: Vec<NumberedLoop> = components
            .iter()
            .filter(|component| component.len() > 1)
            .map(|component| number_loop(a, component, &mut number_in_block, &mut block_row))
            .collect();
        let block_row = Arc::new(block_row);
        let mut numbered = numbered.into_iter();
        let blocks = components
            .iter()
            .map(|component| match component[..] {
                [row] => Block::Single(row as u32),
                _ => Block::Loop(Box::new(LoopGmres::new(
                    numbered.next().expect("one numbering per loop"),
                    &block_row,
                    transpose,
                    preconditioner,
                    &diagonal_entry,
                ))),
            })
            .collect();
        Ok(GmresPlan {
            n,
            nnz: a.nnz(),
            transpose,
            diagonal_entry,
            blocks,
            block_of_row,
            pattern,
            check_finite: true,
        })
    }

    /// Whether `a` has the pattern the plan was made for.
    pub(crate) fn same_pattern(&self, a: &Csc) -> bool {
        self.pattern.colptr == a.colptr && self.pattern.rowidx == a.rowidx
    }

    /// Use `threads` threads for the matrix-vector products (as
    /// [`Options::resolve_thread_count`](crate::Options::resolve_thread_count) counts
    /// them): a pool of this plan's own (shared with its clones) when there are several,
    /// made at the first product that is split.
    pub fn set_threads(&mut self, threads: usize) {
        self.set_pool(Threads::new(threads));
    }

    /// Whether [`solve`](GmresPlan::solve) and [`solve_values`](GmresPlan::solve_values)
    /// scan the values of the matrix and `b` for NaN and infinity. On when the plan is
    /// made. The scan reads every value once, a small share of a solve. A caller that
    /// knows its values are finite can turn it off.
    ///
    /// Without the scan a NaN or an infinity in the matrix or in `b` is not an error. The
    /// solve does not panic, and most often it ends with `converged: false`, but it may
    /// report `converged: true` for an `x` that is not a solution.
    pub fn set_check_finite(&mut self, on: bool) {
        self.check_finite = on;
    }

    /// `set_threads` on the threads of a cache.
    pub(crate) fn set_pool(&mut self, threads: Threads) {
        for block in &mut self.blocks {
            if let Block::Loop(loop_gmres) = block {
                loop_gmres.chunks = loop_gmres.op.chunks(threads.count());
                loop_gmres.threads = threads.clone();
            }
        }
    }

    /// Solve op(A) x = b for a matrix `a` with the plan's pattern, with restarted
    /// right-preconditioned GMRES and classical Gram–Schmidt with reorthogonalization
    /// (BLAS-2), on each loop of the matrix (see [`GmresPlan::new`]). `x` holds the initial
    /// guess, of which only the rows of the loops are read: the others are substituted. A
    /// matrix without loops is solved by substitution alone, with no product.
    ///
    /// An iterate is accepted when its componentwise backward error is at most
    /// `tolerance.max(1e-13)`, whatever tighter tolerance is asked: the error
    /// [`Csc::componentwise_backward_error`] gives for the loop's rows and columns as a
    /// matrix of its own, with the loop's part of the right-hand side, every row measured
    /// against its own terms. `backward_error` holds the value reached. GMRES measures it
    /// after each cycle. A cycle ends at the residual norm `tolerance` · ‖b‖∞ / 2, or when
    /// its residual estimate has not halved over the last 32 products. When the residual
    /// norm is at that target already and the error is not, what is left is in rows of
    /// small terms, which the norm does not see: one sweep of the preconditioner,
    /// x += M⁻¹ r, counted as a product, instead of a cycle. The solve declines when the
    /// error has not halved since a measure 32 products or more before, or after
    /// `max_matvecs` products. Either way `converged` is false, `backward_error` is the
    /// value reached (see [`GmresStats::backward_error`]), `x` is not a solution, and the
    /// caller factorizes. GMRES also declines when a diagonal value of `a` is 0.0 or its
    /// reciprocal is not finite. On a matrix of several loops (see [`GmresPlan::new`])
    /// `max_matvecs` is the budget of each loop.
    ///
    /// The rule that the error must halve within 32 products declines a solve that would
    /// converge when the demand reaches part of a loop only after more products than that:
    /// every iterate then has a row at the edge of the part reached, whose x is still zero
    /// and whose error is 1 (a ring that a unit demand reaches one process per product,
    /// with the diagonal as the preconditioner). The price is a factorization, whose answer
    /// is exact; no unit demand of the LCA and input-output matrices tested does this.
    ///
    /// A cycle of GMRES on a loop of r rows keeps `restart.min(max_matvecs).max(2)`
    /// vectors of r values; with it the solve allocates about
    /// 8 · (r · (m + 1) + (m + 1) · m + 12 r + n) bytes for m vectors (r = n for a matrix
    /// that is one loop). A budget whose basis no allocation can hold is declined before
    /// the first product.
    ///
    /// # Errors
    ///
    /// Checked in this order, before anything is computed; `x` is then untouched:
    ///
    /// * [`Error::PatternMismatch`]: `a` does not have the pattern of the matrix the plan
    ///   was made for (its column pointers and row indices are compared);
    /// * [`Error::DimensionMismatch`]: `b` or `x` does not hold n values (`got` is its
    ///   length);
    /// * [`Error::NonFiniteRhs`] (column 0): `b` holds a NaN or an infinity;
    /// * [`Error::NonFiniteMatrix`]: `a` does.
    ///
    /// The last two are the scan that [`set_check_finite`](GmresPlan::set_check_finite)
    /// turns off.
    ///
    /// A NaN `tolerance` accepts nothing: after these checks the solve declines at once,
    /// with no product and `x` untouched.
    ///
    /// ```
    /// use fastlca_solver::iterative::{GmresPlan, Preconditioner};
    /// use fastlca_solver::Csc;
    ///
    /// # fn main() -> Result<(), fastlca_solver::Error> {
    /// let a = Csc::from_triplets(2, vec![(0, 0, 1.0), (1, 0, -0.2), (0, 1, -0.5), (1, 1, 1.0)]);
    /// // once per pattern
    /// let mut plan = GmresPlan::new(&a, false, Preconditioner::Auto)?;
    /// let mut x = [0.0, 0.0];
    /// let stats = plan.solve(&a, &[1.0, 0.0], &mut x, 1e-14, 20, 100)?;
    /// assert!(stats.converged && (x[0] - 1.0 / 0.9).abs() < 1e-12);
    ///
    /// // other values in the same pattern: the same plan
    /// let mut b = a.clone();
    /// b.values_mut()[1] = -0.4;
    /// let stats = plan.solve(&b, &[1.0, 0.0], &mut x, 1e-14, 20, 100)?;
    /// assert!(stats.converged && (x[0] - 1.0 / 0.8).abs() < 1e-12);
    ///
    /// // a draw written into the values of one matrix: no pattern to compare
    /// b.values_mut()[1] = -0.3;
    /// let stats = plan.solve_values(b.values(), &[1.0, 0.0], &mut x, 1e-14, 20, 100)?;
    /// assert!(stats.converged && (x[0] - 1.0 / 0.85).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    pub fn solve(
        &mut self,
        a: &Csc,
        b: &[f64],
        x: &mut [f64],
        tolerance: f64,
        restart: usize,
        max_matvecs: usize,
    ) -> Result<GmresStats, Error> {
        if !self.same_pattern(a) {
            return Err(Error::PatternMismatch);
        }
        self.solve_values(&a.values, b, x, tolerance, restart, max_matvecs)
    }

    /// `solve` from the values alone, in the order of the matrix the plan was made for:
    /// there is no pattern to compare, as in
    /// [`Factorization::refactor_values`](crate::Factorization::refactor_values). For Monte
    /// Carlo, which writes each draw into one array.
    ///
    /// # Errors
    ///
    /// [`Error::PatternMismatch`] when `values` does not hold one value per entry of the
    /// pattern, then those of [`solve`](GmresPlan::solve), in the same order.
    pub fn solve_values(
        &mut self,
        values: &[f64],
        b: &[f64],
        x: &mut [f64],
        tolerance: f64,
        restart: usize,
        max_matvecs: usize,
    ) -> Result<GmresStats, Error> {
        if values.len() != self.nnz {
            return Err(Error::PatternMismatch);
        }
        for got in [b.len(), x.len()] {
            if got != self.n {
                return Err(Error::DimensionMismatch { expected: self.n, got });
            }
        }
        if self.check_finite {
            if !all_finite(b) {
                return Err(Error::NonFiniteRhs { column: 0 });
            }
            if !all_finite(values) {
                return Err(Error::NonFiniteMatrix);
            }
        }
        // (a NaN `tolerance` accepts nothing: `max` with the floor would replace it)
        if tolerance.is_nan() {
            return Ok(GmresStats {
                matvecs: 0,
                backward_error: f64::INFINITY,
                converged: false,
                loops: 0,
            });
        }
        Ok(self.solve_prechecked(values, b, x, tolerance, restart, max_matvecs))
    }
}
