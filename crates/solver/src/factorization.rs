//! The interface of the solver: `Symbolic` (the analysis of a sparsity
//! pattern), then `Factorization` (the factors of one set of values), then its solves.

use crate::checked::{Analysis, CheckColumns, CheckedFactorization};
use crate::error::Error;
use crate::matrix::Csc;
use crate::options::Options;
use crate::threads::Threads;
use std::sync::Arc;

/// The analysis of a sparsity pattern, and the options its factorizations are made with.
///
/// The analysis (block triangular form, fill-reducing order, elimination structure) is
/// immutable and shared: `clone` copies a pointer, and a `Symbolic` can be sent to and
/// used from several threads. Make it once per pattern and factorize every matrix that
/// has the pattern from it.
///
/// One part of the analysis depends on values: when a diagonal entry is missing, the
/// rows are put in the order that gives the matrix a diagonal (the reference product of
/// each process), and that order comes from the values of the matrix given to `new`. The
/// matrices factorized later keep it.
///
/// With more than one thread ([`Options::threads`]) a `Symbolic` has a pool of that many
/// threads, made the first time work is split (the analysis of a large matrix, or the
/// first factorization), and shared
/// with its clones, with the `Symbolic`s [`with_options`](Self::with_options) makes for
/// the same count, and with every factorization made from them. The threads end when
/// the last of these is dropped: a factorization keeps them after its `Symbolic` is
/// gone.
#[derive(Clone)]
pub struct Symbolic {
    analysis: Arc<Analysis>,
    options: Options,
    threads: Threads,
}

impl Symbolic {
    /// Analyzes `a`. A matrix beyond the sizes the analysis can index (2³² entries, a block
    /// beyond the 32-bit integers of AMD, or factors with a dense front of more than 65,536
    /// rows) is [`Error::Malformed`].
    ///
    /// The [crate documentation](crate) has an example from the analysis to the solve.
    pub fn new(a: &Csc, options: &Options) -> Result<Symbolic, Error> {
        // (the count resolved once: `options()` then reports the one it runs on)
        let opts = &options.threads(Options::resolve_thread_count(options.threads));
        let threads = Threads::new(opts.threads);
        Symbolic::new_on(a, opts, &threads, threads.clone())
    }

    /// `new` with the analysis on `analysis` and everything else on `threads` (which has
    /// `opts.threads` threads): for a cache, whose pools these are.
    pub(crate) fn new_on(
        a: &Csc,
        opts: &Options,
        analysis: &Threads,
        threads: Threads,
    ) -> Result<Symbolic, Error> {
        Ok(Symbolic {
            analysis: Arc::new(Analysis::new(a, opts.aligns(), analysis)?),
            options: *opts,
            threads,
        })
    }

    /// Factorizes `a`, which must have the analyzed pattern: its column pointers and row
    /// indices are compared with it.
    pub fn factor(&self, a: &Csc) -> Result<Factorization, Error> {
        if !self.analysis.same_pattern(a) {
            return Err(Error::PatternMismatch);
        }
        self.factor_values(&a.values)
    }

    /// `factor` from the values alone, in the order of the analyzed matrix, for a caller
    /// in the crate that has just compared the pattern or made this analysis from it.
    pub(crate) fn factor_values(&self, vals: &[f64]) -> Result<Factorization, Error> {
        Ok(Factorization {
            checked: CheckedFactorization::new(
                self.analysis.clone(),
                &self.options,
                &self.threads,
                vals,
            )?,
            symbolic: self.clone(),
        })
    }

    /// The same analysis with other options, when the two sets of options agree on what
    /// shapes the analysis: today, on whether the precision is `F32` (which does not
    /// align rows). The threads, the check, the scans, the tolerance and the tuning are
    /// free. None otherwise. For the same thread count the threads are this `Symbolic`'s;
    /// for another, a pool of their own.
    pub fn with_options(&self, options: Options) -> Option<Symbolic> {
        let count = Options::resolve_thread_count(options.threads);
        self.with_options_on(
            options.threads(count),
            if count == self.threads.count() { self.threads.clone() } else { Threads::new(count) },
        )
    }

    /// `with_options` on `threads` (`opts.threads` of them).
    pub(crate) fn with_options_on(&self, opts: Options, threads: Threads) -> Option<Symbolic> {
        (opts.aligns() == self.analysis.aligns()).then(|| Symbolic {
            analysis: self.analysis.clone(),
            options: opts,
            threads,
        })
    }

    /// The options its factorizations are made with, the thread count as it runs on it
    /// (0 there is the core count, and a count above `Options::MAX_THREADS` that many),
    /// whether it was made by `new`, by a cache or by `with_options`.
    pub fn options(&self) -> &Options {
        &self.options
    }

    /// Rows (and columns) of the analyzed matrix.
    pub fn n(&self) -> usize {
        self.analysis.n()
    }

    /// Whether `a` has the analyzed pattern: what `factor` and `refactor` require.
    pub fn same_pattern(&self, a: &Csc) -> bool {
        self.analysis.same_pattern(a)
    }

    /// Whether the two point to one analysis (as after `clone`, `with_options`, or a hit
    /// of [`Cache::analyze`](crate::Cache::analyze)). Feature `internals`.
    #[cfg(feature = "internals")]
    pub fn ptr_eq(&self, other: &Symbolic) -> bool {
        Arc::ptr_eq(&self.analysis, &other.analysis)
    }
}

/// The factors of one matrix.
///
/// The solves take `&self`: several threads can solve with one factorization at the same
/// time. A right-hand side is a slice of k columns of n values, one after the other, and
/// is overwritten with the solution; k is `b.len() / n`.
///
/// With [`Precision::F32`](crate::Precision::F32) the factors are single precision and nothing corrects or
/// checks them: `solve` returns what the factors give.
pub struct Factorization {
    symbolic: Symbolic,
    checked: CheckedFactorization,
}

impl Factorization {
    /// Factorizes another matrix of the same pattern. The new factors of a block are made
    /// while its old ones are alive (the promoted f64 factors of mixed precision go
    /// first), so the peak of a refactorization is two sets of factors and the fronts in
    /// flight, more if a solve needed a rescue: its factors go once the new ones exist.
    /// The memory the old factors leave is what the next refactorization takes. The
    /// pattern is compared. After an error (also [`Error::Singular`] and
    /// [`Error::NonFiniteMatrix`]) the factorization cannot be used: every solve of one
    /// or more columns returns that error, with `b` set to NaN, until a `refactor` or
    /// `refactor_values` succeeds.
    pub fn refactor(&mut self, a: &Csc) -> Result<(), Error> {
        if !self.symbolic.analysis.same_pattern(a) {
            return self.checked.fail(Error::PatternMismatch);
        }
        self.checked.factor_values(&a.values)
    }

    /// `refactor` from the values alone, in the order of the analyzed matrix: there is no
    /// pattern to compare. For Monte Carlo, which writes each draw into one array.
    ///
    /// ```
    /// use fastlca_solver::{Csc, Error, Options, Precision, Symbolic};
    ///
    /// # fn main() -> Result<(), Error> {
    /// let a = Csc::from_triplets(2, vec![(0, 0, 1.0), (1, 0, -0.2), (0, 1, -0.5), (1, 1, 1.0)]);
    /// let mut lu = Symbolic::new(&a, &Options::new(Precision::F64))?.factor(&a)?;
    ///
    /// // a draw: the values in the order of `a.values()`, the first one now 2.0
    /// let draw = [2.0, -0.2, -0.5, 1.0];
    /// lu.refactor_values(&draw)?;
    /// let mut x = vec![1.0, 0.0];
    /// lu.solve(&mut x)?;
    /// assert!((x[0] - 1.0 / 1.9).abs() < 1e-12 && (x[1] - 0.2 / 1.9).abs() < 1e-12);
    ///
    /// // another number of values is refused
    /// assert!(matches!(lu.refactor_values(&draw[..3]), Err(Error::PatternMismatch)));
    /// # Ok(())
    /// # }
    /// ```
    pub fn refactor_values(&mut self, values: &[f64]) -> Result<(), Error> {
        self.checked.factor_values(values)
    }

    /// Solves A X = B in place.
    ///
    /// With the check on, which columns are verified (one product with the matrix each)
    /// depends on the matrix and on the number of columns:
    ///
    /// * At most 64 entries per column on average (the LCA matrices): every column of up
    ///   to four. Of a larger batch, the first column and one in 16.
    /// * More than 64 entries per column (dense input-output tables), where the product costs
    ///   as much as many solves: one column in 256, also when the columns come one per call.
    ///
    /// The sample is taken only after a probe solve through the factors alone, made once
    /// per factorization and direction, has passed. If it fails, or once a sampled
    /// column fails, every column of this and of every later solve is verified. Every
    /// column is tested for non-finite values. With a tolerance below the default
    /// ([`Options::check_tolerance`]) every column is verified, and those above the
    /// tolerance are refined. [`solve_with_full_check`](Self::solve_with_full_check)
    /// verifies every column whatever the matrix.
    pub fn solve(&self, b: &mut [f64]) -> Result<(), Error> {
        self.checked.solve(b, false, CheckColumns::Sampled)
    }

    /// Solves Aᵀ X = B in place.
    pub fn solve_transposed(&self, b: &mut [f64]) -> Result<(), Error> {
        self.checked.solve(b, true, CheckColumns::Sampled)
    }

    /// `solve` with every column verified, for a caller that uses every column (an
    /// intensity matrix). With the check off ([`Options::check`]) or [`Precision::F32`](crate::Precision::F32)
    /// there is no check to make full: it is `solve`.
    ///
    /// ```
    /// use fastlca_solver::{Csc, Options, Precision, Symbolic};
    ///
    /// # fn main() -> Result<(), fastlca_solver::Error> {
    /// // A = [ 1.0  0.0 -1.0 ]
    /// //     [ 0.0  2.0  0.0 ]
    /// //     [ 0.0  0.0  4.0 ]
    /// let a = Csc::from_triplets(3, vec![(0, 0, 1.0), (1, 1, 2.0), (0, 2, -1.0), (2, 2, 4.0)]);
    /// let lu = Symbolic::new(&a, &Options::new(Precision::Mixed))?.factor(&a)?;
    ///
    /// // two right-hand sides of three values each, one after the other
    /// let mut b = vec![1.0, 2.0, 4.0, 0.0, 0.0, 4.0];
    /// lu.solve_with_full_check(&mut b)?;
    /// let want = [2.0, 1.0, 1.0, 1.0, 0.0, 1.0];
    /// assert!(b.iter().zip(want).all(|(x, w)| (x - w).abs() < 1e-12));
    /// # Ok(())
    /// # }
    /// ```
    pub fn solve_with_full_check(&self, b: &mut [f64]) -> Result<(), Error> {
        self.checked.solve(b, false, CheckColumns::Every)
    }

    /// `solve_transposed` with every column verified.
    pub fn solve_transposed_with_full_check(&self, b: &mut [f64]) -> Result<(), Error> {
        self.checked.solve(b, true, CheckColumns::Every)
    }

    /// What the factors give, with no check and no repair: X = M⁻¹ B for the matrix M
    /// that was factorized, as with the check off. For a caller that uses the factors as
    /// the preconditioner of another matrix and checks the result itself
    /// ([`solve_perturbed`](Self::solve_perturbed),
    /// [`solve_perturbed_batch`](Self::solve_perturbed_batch)).
    pub(crate) fn solve_factors_only(&self, b: &mut [f64], transpose: bool) -> Result<(), Error> {
        self.checked.solve(b, transpose, CheckColumns::None)
    }

    /// `solve` with no check and no repair, whatever the options say: what the factors
    /// give. Feature `internals`, for a caller that uses the factors as a preconditioner
    /// and checks the result itself.
    #[cfg(feature = "internals")]
    pub fn solve_without_check(&self, b: &mut [f64]) -> Result<(), Error> {
        self.solve_factors_only(b, false)
    }

    /// `solve_transposed` with no check and no repair. Feature `internals`.
    #[cfg(feature = "internals")]
    pub fn solve_transposed_without_check(&self, b: &mut [f64]) -> Result<(), Error> {
        self.solve_factors_only(b, true)
    }

    /// Solves A x = b for a perturbed matrix `a`, without a new factorization: `a` has the
    /// pattern of the factorized matrix and other values (a Monte Carlo draw, a changed
    /// parameter), and these factors serve as the preconditioner of GMRES. `x` is the
    /// starting guess and is overwritten with the solution; the solution of the factorized
    /// matrix (`solve` of `b`) is a good one.
    ///
    /// Returns how many times the factors were applied, at most
    /// `max_preconditioner_solves`, or None when the componentwise backward error of `x`
    /// for `a` did not reach `tolerance` (at least 1e-13); a NaN `tolerance` returns None
    /// at once. With None the caller refactorizes (`refactor`) and solves. The pattern of
    /// `a` is not compared: with another pattern the factors are only a worse
    /// preconditioner, and the result is still verified by the iteration, against `a`.
    ///
    /// Errors found before anything is computed leave `x` untouched:
    /// [`Error::DimensionMismatch`] when `b` or `x` does not hold `a.n()` values,
    /// [`Error::NonFiniteRhs`] (column 0) for a NaN or infinity in `b`,
    /// [`Error::NonFiniteMatrix`] for one in `a`, whatever
    /// [`Options::check_finite`] says. An error of the factors (a factorization that
    /// failed) ends the iteration and is returned; `x` is then unspecified.
    ///
    /// ```
    /// use fastlca_solver::{Csc, Options, Symbolic};
    ///
    /// # fn main() -> Result<(), fastlca_solver::Error> {
    /// let a = Csc::from_triplets(2, vec![(0, 0, 1.0), (1, 0, -0.2), (0, 1, -0.5), (1, 1, 1.0)]);
    /// let lu = Symbolic::new(&a, &Options::default())?.factor(&a)?;
    ///
    /// // the same pattern, one value moved
    /// let mut near = a.clone();
    /// near.values_mut()[1] = -0.21;
    /// let b = [1.0, 0.0];
    /// let mut x = b.to_vec();
    /// lu.solve(&mut x)?; // the start: the solution for `a`
    /// let used = lu.solve_perturbed(&near, &b, &mut x, 1e-13, 40)?;
    /// assert!(used.is_some());
    /// // x solves the perturbed system: x0 = 1 / (1 - 0.105), x1 = 0.21 x0
    /// assert!((x[0] - 1.0 / 0.895).abs() < 1e-12 && (x[1] - 0.21 / 0.895).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    pub fn solve_perturbed(
        &self,
        a: &Csc,
        b: &[f64],
        x: &mut [f64],
        tolerance: f64,
        max_preconditioner_solves: usize,
    ) -> Result<Option<usize>, Error> {
        crate::iterative::solve_perturbed_with(
            a,
            |v| self.solve_factors_only(v, false),
            b,
            x,
            tolerance,
            max_preconditioner_solves,
        )
    }

    /// [`solve_perturbed`](Self::solve_perturbed) for a batch of perturbed matrices (Monte
    /// Carlo draws) and one right-hand side `b`, in lockstep: each application of the
    /// factors is one solve of the vectors of every draw still iterating, so the factors
    /// are read once per step for the whole batch. `xs` holds one starting guess per
    /// matrix and is overwritten with the solutions. Every draw goes through the iteration
    /// of `solve_perturbed`, with its own budget of `max_preconditioner_solves`.
    ///
    /// Returns the applications of the factors, as many as the draw that took the most,
    /// and which draws reached `tolerance` (none, with no application, for a NaN
    /// `tolerance`); a draw that did not is for the caller to factorize. An empty batch
    /// returns no application and no draw.
    ///
    /// Errors found before anything is computed leave `xs` untouched:
    /// [`Error::DimensionMismatch`] unless there is one starting guess per matrix, every
    /// matrix has the rows of the first, and `b` and every starting guess hold that many
    /// values (its `expected` is the number of matrices when the count of starting guesses
    /// differs, else the rows);
    /// [`Error::NonFiniteRhs`] (column 0) for a NaN or infinity in `b`;
    /// [`Error::NonFiniteMatrix`] for one in any matrix. An error of the factors ends the
    /// iteration and is returned; `xs` is then unspecified.
    pub fn solve_perturbed_batch(
        &self,
        matrices: &[Csc],
        b: &[f64],
        xs: &mut [Vec<f64>],
        tolerance: f64,
        max_preconditioner_solves: usize,
    ) -> Result<(usize, Vec<bool>), Error> {
        crate::iterative::solve_perturbed_batch_with(
            matrices,
            |v| self.solve_factors_only(v, false),
            b,
            xs,
            tolerance,
            max_preconditioner_solves,
        )
    }

    /// Rows (and columns) of the matrix.
    pub fn n(&self) -> usize {
        self.symbolic.n()
    }

    /// Non-zeros in the factors (L + U, with the diagonal and the entries between blocks).
    pub fn factor_nnz(&self) -> usize {
        self.checked.factors().lu_nnz()
    }

    /// The analysis this factorization was made from, with its options.
    pub fn symbolic(&self) -> &Symbolic {
        &self.symbolic
    }

    /// The order of unit right-hand sides in which consecutive columns of A⁻¹ share most
    /// of their structure, for a caller that wants many of them. None when the rows were
    /// aligned: there is no such order then. Feature `internals`.
    #[cfg(feature = "internals")]
    pub fn column_order(&self) -> Option<Vec<usize>> {
        self.checked.column_order()
    }

    /// A line about the factorization for reports: blocks, fronts, flops, and whether
    /// rows were aligned or a rescue is in use. Its text is not a stable format.
    pub fn info(&self) -> String {
        self.checked.info()
    }

    /// Whether `a` is the matrix these factors are of: the same pattern and the same
    /// values. False after a `refactor` that failed. For the cache, which keeps the
    /// factors of a matrix for the next call with it.
    pub(crate) fn factors_are_of(&self, a: &Csc) -> bool {
        self.checked.is_factor_of(a)
    }

    /// Whether `a` is the matrix these factors are of: the same pattern and the same
    /// values. False after a `refactor` that failed. Feature `internals`.
    #[cfg(feature = "internals")]
    pub fn is_factor_of(&self, a: &Csc) -> bool {
        self.factors_are_of(a)
    }
}
