//! What a factorization is made with: `Options`, with the `Precision` of the factors and
//! the default tolerance of the check. Every stage of the solver reads these settings, so
//! they are defined apart from the stages and depend on none of them.

use crate::tuning::Tuning;

/// The precision of the factors, and whether the solves refine them.
#[non_exhaustive]
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Precision {
    /// f64 factors.
    F64,
    /// f32 factors + f64 iterative refinement
    Mixed,
    /// f32 factors, no refinement: only as a preconditioner (Krylov restores accuracy)
    F32,
}

/// Componentwise backward error up to which a solve is accepted as it is (the default
/// tolerance), and up to which the factors of a batch are trusted.
pub(crate) const DEFAULT_TOLERANCE: f64 = 1e-10;

/// What a factorization is made with.
///
/// ```
/// use fastlca_solver::{Options, Precision};
///
/// let opts = Options::new(Precision::Mixed).threads(4).check_tolerance(Options::TIGHT_TOLERANCE);
/// assert!(opts.check && opts.threads == 4);
/// ```
///
/// `==` compares the fields as they are written: two NaN tolerances are not equal, though
/// both count as the default. [`Cache`](crate::Cache) compares what the options mean.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// Precision of the factors of the cyclic core. `Mixed` (f32 factors corrected in
    /// f64) is the fastest; `F32` alone is only a preconditioner: its solves are
    /// neither refined nor checked.
    pub precision: Precision,
    /// Threads of everything a [`Symbolic`](crate::Symbolic) made with these options and its
    /// factorizations do: the analysis, the factorization (independent branches of the
    /// elimination tree, the assembly of big fronts), products with big blocks, batches
    /// of many right-hand sides. With 1 (the default) all of it runs on the calling
    /// thread. With a count, on a pool of that many threads (see [`Symbolic`](crate::Symbolic)). 0 means
    /// every core the machine gives the process. More than [`Options::MAX_THREADS`]
    /// counts as that many ([`Options::resolve_thread_count`]).
    ///
    /// Results with different counts can differ, in the last bits in f64 and by more in
    /// mixed precision, and so can results with 0 on machines with different core counts:
    /// the crate documentation says which steps depend on the count ("Threads"). A program
    /// that needs the same bits on every machine passes a count.
    ///
    /// # Panics
    ///
    /// The threads are started the first time work is split. When the operating system
    /// refuses to start them, the call that splits the work panics.
    pub threads: usize,
    /// Verify solves and repair or report the ones that fail (default). Not every column
    /// is verified: a batch, and any solve of a matrix with more than 64 entries per
    /// column, is sampled once the factors passed a probe ([`Factorization::solve`](crate::Factorization::solve) has
    /// the rule, [`Factorization::solve_with_full_check`](crate::Factorization::solve_with_full_check) verifies every column). Off:
    /// every solve returns what the factors give, as KLU or UMFPACK without refinement
    /// do. What stays on is what costs next to nothing per solve: singular and non-finite
    /// input is still an error (the second unless [`check_finite`](Options::check_finite)
    /// is off), and rows are still aligned when the diagonal is missing.
    pub check: bool,
    /// Scan the values of a matrix at each factorization and every right-hand side for
    /// NaN and infinity, and return [`Error::NonFiniteMatrix`](crate::Error::NonFiniteMatrix) or
    /// [`Error::NonFiniteRhs`](crate::Error::NonFiniteRhs) (default). Off, for a caller
    /// that knows its values are finite, the scans are skipped and nothing else changes:
    /// sizes, patterns and singularity are still checked, and a NaN that reaches a pivot
    /// is still `NonFiniteMatrix` or [`Error::Singular`](crate::Error::Singular).
    ///
    /// The scan reads each value once. What turning it off saves is small next to a
    /// factorization, and largest for a solve answered from kept factors of a dense
    /// input-output table, where the scan of the matrix is a visible share of the solve.
    ///
    /// What can go wrong with it off: nothing panics and nothing is unsafe, but a NaN or
    /// an infinity in the matrix or in a right-hand side is not reported as such. It may
    /// end as another error, as [`Error::AccuracyNotReached`](crate::Error::AccuracyNotReached) when
    /// [`check`](Options::check) is on, or as NaN in the solution.
    pub check_finite: bool,
    /// Componentwise backward error max_i |r_i| / (|A||x| + |b|)_i that a verified solve
    /// must reach without refinement (default 1e-10; a solve above it is refined to
    /// 1e-13 or as far as it improves). [`Options::TIGHT_TOLERANCE`] refines every solve
    /// to rounding level. A negative or non-finite value counts as the default.
    pub check_tolerance: f64,
    /// Thresholds and switches of the factorization, for experiments (feature
    /// `internals`). The default is the measured best: see [`Tuning`].
    #[cfg(feature = "internals")]
    pub tuning: Tuning,
    /// Without the feature `internals`, the default tuning.
    #[cfg(not(feature = "internals"))]
    pub(crate) tuning: Tuning,
}

impl Default for Options {
    fn default() -> Self {
        Options::new(Precision::F64)
    }
}

impl Options {
    /// The tolerance that reproduces UMFPACK's accuracy: every solve gets the refinement
    /// step that brings its componentwise backward error to rounding level, at the cost
    /// of one more solve and two more products with the matrix per right-hand side.
    pub const TIGHT_TOLERANCE: f64 = 1e-15;

    /// The most threads the crate uses ([`Options::threads`]): no machine the crate is
    /// for has more cores, and a count from a bad setting (`usize::MAX`) must not start
    /// millions of threads or allocate for them.
    pub const MAX_THREADS: usize = 1024;

    /// The thread count `threads` stands for: 0 is every core the machine gives the
    /// process (`std::thread::available_parallelism`, 1 when it cannot tell), and a count
    /// above [`Options::MAX_THREADS`] is that many. Everything in the crate that uses a
    /// thread count goes through this, once per call, and so do the comparisons of
    /// options: 5000 threads and 1024 are the same options, and so are 0 and the core
    /// count. Public so that a program that makes a pool of its own counts the same way.
    pub fn resolve_thread_count(threads: usize) -> usize {
        let count = if threads == 0 {
            std::thread::available_parallelism().map_or(1, |n| n.get())
        } else {
            threads
        };
        count.min(Options::MAX_THREADS)
    }

    /// One thread, the check and the scans on, the tolerance 1e-10.
    pub fn new(precision: Precision) -> Options {
        Options {
            precision,
            threads: 1,
            check: true,
            check_finite: true,
            check_tolerance: DEFAULT_TOLERANCE,
            tuning: Tuning::default(),
        }
    }

    /// These options with `threads` threads (see [`Options::threads`](#structfield.threads)).
    pub fn threads(mut self, threads: usize) -> Options {
        self.threads = threads;
        self
    }

    /// These options with the check of solves on or off.
    pub fn check(mut self, on: bool) -> Options {
        self.check = on;
        self
    }

    /// These options with the scans for NaN and infinity on or off.
    pub fn check_finite(mut self, on: bool) -> Options {
        self.check_finite = on;
        self
    }

    /// These options with `tolerance` as the tolerance of the check
    /// ([`Options::check_tolerance`](#structfield.check_tolerance)).
    pub fn check_tolerance(mut self, tolerance: f64) -> Options {
        self.check_tolerance = tolerance;
        self
    }

    /// These options with `tuning` as the experiment settings of the factorization
    /// (feature `internals`).
    #[cfg(feature = "internals")]
    pub fn tuning(mut self, tuning: Tuning) -> Options {
        self.tuning = tuning;
        self
    }

    /// The tolerance the check works with: `check_tolerance`, or the default when that is
    /// negative or not finite.
    pub(crate) fn effective_tolerance(&self) -> f64 {
        if self.check_tolerance.is_finite() && self.check_tolerance >= 0.0 {
            self.check_tolerance
        } else {
            DEFAULT_TOLERANCE
        }
    }

    /// Whether factorizations made with the two sets of options behave the same: the
    /// fields are equal, with the tolerance as the check counts it (`==` on the struct
    /// tells two NaN tolerances apart, and NaN from the default it stands for).
    pub(crate) fn same_as(&self, other: &Options) -> bool {
        (self.precision == other.precision
            && Options::resolve_thread_count(self.threads)
                == Options::resolve_thread_count(other.threads)
            && self.check == other.check)
            && self.check_finite == other.check_finite
            && self.effective_tolerance() == other.effective_tolerance()
            && self.tuning == other.tuning
    }

    /// What of the options shapes the analysis: whether rows are aligned when the
    /// diagonal is missing. `Precision::F32` does not align them; the threads, the check,
    /// the scans, the tolerance and the tuning change nothing in the analysis.
    pub(crate) fn aligns(&self) -> bool {
        self.precision != Precision::F32
    }
}
