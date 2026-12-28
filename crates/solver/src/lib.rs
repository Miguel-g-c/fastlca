//! The fastLCA solver: sparse LU for the technology matrices of life cycle assessment.
//!
//! A technology matrix is mostly a supply chain that can be sorted, plus a core of
//! processes that feed each other. The solver sorts the chain (block triangular form),
//! factorizes only the core (multifrontal LU, in f64 or with f32 factors corrected in
//! f64) and verifies its solves ([`Factorization::solve`] says which columns).
//!
//! ```
//! use fastlca_solver::{Csc, Options, Precision, Symbolic};
//!
//! # fn main() -> Result<(), fastlca_solver::Error> {
//! // two processes that use each other's product:  A = [ 1.0  -0.5 ]
//! //                                                    [-0.2   1.0 ]
//! let a = Csc::from_triplets(2, vec![(0, 0, 1.0), (1, 0, -0.2), (0, 1, -0.5), (1, 1, 1.0)]);
//!
//! let sym = Symbolic::new(&a, &Options::new(Precision::F64))?; // once per sparsity pattern
//! let mut lu = sym.factor(&a)?; // once per set of values
//! let mut x = vec![1.0, 0.0]; // the demand: one unit of the first product
//! lu.solve(&mut x)?; // once per right-hand side, in place
//! assert!((x[0] - 1.0 / 0.9).abs() < 1e-12 && (x[1] - 0.2 / 0.9).abs() < 1e-12);
//!
//! // other values in the same pattern: the analysis is reused, new factors replace the old
//! let mut b = a.clone();
//! b.values_mut()[1] = -0.4;
//! lu.refactor(&b)?;
//! let mut y = vec![0.0, 1.0, 1.0, 0.0]; // two right-hand sides, one after the other
//! lu.solve_transposed(&mut y)?;
//! # Ok(())
//! # }
//! ```
//!
//! # Scope
//!
//! This is not a general sparse solver. It is fast because it relies on what technology
//! and input-output matrices (A = I − Z up to scaling) have in common:
//!
//! * a non-zero on every diagonal entry (the reference product), so the block triangular
//!   form needs no matching step;
//! * a diagonal that dominates, so pivots stay on it: the fill-reducing order is kept as
//!   planned and big fronts are factored without row swaps;
//! * a part of the system that is on no loop, solved by substitution;
//! * a few products that thousands of processes use, which the ordering eliminates last,
//!   so that the fill-in ends in one dense block for BLAS.
//!
//! On a matrix that does not fit, the solver does not guess. Rows are aligned first when a
//! diagonal entry is missing. Solves are checked: every column, or a sample of the columns
//! once the factors passed a probe ([`Factorization::solve`] has the rule). A column that
//! fails is refined, then the matrix is factorized again after a matching, then with
//! threshold partial pivoting (only when its largest loop has at most 8,000 rows). If
//! nothing reaches the accuracy, the solve returns [`Error::AccuracyNotReached`] and NaN
//! in the columns that failed, never numbers that failed the check. A singular matrix is
//! an error when it is factorized. So outside its scope expect a checked answer that may
//! be slow, or an error, and not an answer in every case where a general solver gives
//! one. With the check turned off ([`Options::check`]) that protection is gone.
//!
//! Two switches in [`Options`] turn checks off, both on by default: [`Options::check`],
//! the verification of solves, and [`Options::check_finite`], the scans of the values and
//! of the right-hand sides for NaN and infinity. Nothing else can be turned off: sizes,
//! patterns, malformed matrices ([`Csc::new`]) and singularity are always checked. A
//! [`iterative::GmresPlan`] that a caller makes has its own switch for its scans
//! ([`iterative::GmresPlan::set_check_finite`]).
//!
//! # Accuracy
//!
//! Every acceptance test uses one error, with the two exceptions below: the componentwise
//! backward error ([`Csc::componentwise_backward_error`])
//!
//! ω = max_i |b − op(A) x|_i / (|op(A)| |x| + |b|)_i,
//!
//! the smallest relative change of the entries of A and b that makes x the exact answer
//! (Oettli and Prager 1964), the backward error LAPACK's refinement (xGERFS) and SuperLU
//! report. Every row is measured against its own terms, so ω does not change with the
//! units of the products and processes. To first order, the error of x relative to its
//! largest component is at most ω times Skeel's condition number, which is small on LCA
//! matrices. A component far below the largest can still be wrong in relative terms, as with
//! any backward-stable solver.
//!
//! * A checked solve of the factorization is returned as it is when ω is at most the
//!   check tolerance ([`Options::check_tolerance`], 1e-10 by default). Otherwise it is
//!   refined toward 1e-13 (or the tolerance, when lower) until ω stops halving, and
//!   returned when ω is then at most 1e-9; else the rescue stages follow (a factorization
//!   after a matching of the rows, refined and accepted the same way, then threshold
//!   partial pivoting, below), and what none of them brings to its threshold is an
//!   [`Error::AccuracyNotReached`]. LAPACK's xGERFS and SuperLU's dgsrfs refine every
//!   solve they are given until ω is at most the unit roundoff, stops halving, or after 5
//!   steps. This solver refines only the solves that fail the check: refining every one
//!   costs one more solve and two more products with the matrix per right-hand side, and
//!   on LCA matrices it moves the answers far less than the check tolerates.
//!   [`Options::TIGHT_TOLERANCE`] refines every solve to rounding level.
//! * GMRES without a factorization ([`Cache::solve_once`], [`iterative::GmresPlan`])
//!   accepts an answer only when ω on each loop is at most 1e-13, and otherwise hands the
//!   loop to the factorization. On the whole matrix ω is then at most 1e-13 plus the
//!   rounding of the residual.
//! * GMRES preconditioned by the factors of a nearby matrix
//!   ([`Factorization::solve_perturbed`]) accepts at 1e-13 too.
//!
//! Two tests differ. The last rescue stage of the check (threshold partial pivoting,
//! tried when refinement fails) measures a row whose terms are tiny against 1e-10 times
//! the largest entry of the row times ‖x‖∞, because pivoting leaves rounding noise where
//! the exact answer is zero. Without that floor some solves the stage answers would fail.
//! Inside a solve in mixed precision, the refinement of a dense block uses a normwise test;
//! the solve is checked on ω like any other.
//!
//! UMFPACK and MUMPS measure rows of small terms another way, with the split of Arioli,
//! Demmel and Duff (such rows get a normwise denominator). GMRES here does not use it:
//! it is a test for the residual of a direct solve, and it accepts answers of GMRES that
//! are far from the solution.
//!
//! # Contents
//!
//! * [`Options`], then [`Symbolic`] (the analysis of a sparsity pattern), then
//!   [`Factorization`] (the factors of one set of values) and its solves. Each step
//!   returns a `Result`: a matrix too large for the analysis, a matrix with another
//!   pattern and a right-hand side of the wrong length are an [`Error`] there, not a
//!   panic. A step cannot be skipped, so there is no "not analyzed" or "not factorized"
//!   state to get wrong. (The methods of [`Csc`] that take arrays whose sizes must
//!   agree do panic when they do not.)
//! * [`Cache`] keeps the analysis of a sparsity pattern for the next matrix that has it,
//!   and answers a single solve the cheapest way ([`Cache::solve_once`]). It is a value
//!   the caller owns: the crate has no cache and no solver object of its own. What it
//!   keeps and whether its one-shot solve tries GMRES are a [`CacheConfig`].
//! * [`iterative`] solves without a new factorization: GMRES preconditioned by the
//!   supply order ([`iterative::GmresPlan`], made once per pattern), or by the factors
//!   of a nearby matrix ([`Factorization::solve_perturbed`]). Its inputs are checked
//!   before anything is computed: a matrix without a diagonal entry is
//!   [`Error::MissingDiagonal`]; another pattern, a vector of the wrong length, a NaN or
//!   an infinity is an [`Error`]. GMRES that gives up returns `converged: false` (or
//!   `None`), and the caller factorizes.
//! * [`Csc`] is the matrix type, with the error measure of the check
//!   ([`Csc::componentwise_backward_error`]). A `Csc` is valid by construction:
//!   [`Csc::new`] checks the arrays it is given and returns [`Error::Malformed`] for a
//!   malformed matrix, so no step gets one.
//! * [`platform`] has what a program that loads the solver sets up once: the allocator,
//!   and whether the solver may set the thread count of the BLAS.
//! * Every factorization uses the thresholds and switches measured best. The feature
//!   `internals` adds `Tuning`, which holds them, as a field of [`Options`] that a
//!   benchmark turns.
//!
//! The modules behind these (the block triangular form, the multifrontal factorization,
//! the ordering, the kernels) are private. The cargo feature `internals` opens parts of
//! them, for a program that measures the solver and for the crate's own tests: the
//! experiment settings (`Tuning`), solves with no check, GMRES with any preconditioner,
//! three questions to an analysis or a factorization (`ptr_eq`, `is_factor_of`,
//! `column_order`), and under `internals` the factorization below the check, the dense
//! kernels, the ordering, the thread control of the BLAS and the cap on the vector
//! level. That feature is outside semantic versioning: anything in it can change in any
//! release.
//!
//! The dense kernels call a BLAS and LAPACK that the build script links: see "Linking a
//! BLAS" below.
//!
//! # Settings
//!
//! Every setting is an argument: the threads, the check and its tolerance are in
//! [`Options`] (and the experiment settings, with the feature `internals`), the one-shot
//! settings in [`CacheConfig`], and what sets the whole process is a function a program
//! calls ([`platform`]). The BLAS has variables of its own (`OPENBLAS_NUM_THREADS`,
//! `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`).
//!
//! # Threads
//!
//! [`Options::threads`] is the number of threads of everything a [`Symbolic`] and its
//! factorizations do: the analysis, the factorization, products with big blocks, batches
//! of many right-hand sides, GMRES in [`Cache::solve_once`]. With 1, the default, all of
//! it runs on the calling thread. With more, it runs on a pool of that many threads:
//!
//! * A [`Symbolic`] made with [`Symbolic::new`] has a pool of its own, made the first
//!   time work is split, and shared with its clones, with the `Symbolic`s
//!   [`with_options`](Symbolic::with_options) makes for the same count and with every
//!   factorization made from them. It holds those threads to its last handle: a
//!   factorization keeps them after its `Symbolic` is gone.
//! * A [`Cache`] gives the analyses it makes one pool per thread count, for all its
//!   patterns, and keeps the pool of every count it was asked for until
//!   [`Cache::clear`] or its drop. With [`CacheConfig::analysis_threads`] its analyses
//!   run on another count than the options' (a program can analyze on every core and do
//!   the rest on one thread): the answers are the same, since the analysis does not
//!   depend on the count.
//! * An [`iterative::GmresPlan`] given several threads with `set_threads` has a pool of its
//!   own.
//!
//! A count of 0 is every core the machine gives the process, and one above
//! [`Options::MAX_THREADS`] (1024) is that many ([`Options::resolve_thread_count`]). The
//! threads are started the first time work is split; when the operating system refuses to
//! start them, the call that splits the work panics.
//!
//! The thread count changes the order in which some numbers are added, so results with
//! different counts can differ: in the last bits in f64, and by more in mixed precision,
//! whose solves are refined to a backward error of 1e-13 and not to rounding level. Every
//! one of them passes the same check. What depends on the count:
//!
//! * the factorization: the count sets how the elimination tree is split into tasks,
//!   and with it the order in which a front receives the updates of its children, and
//!   the threads the BLAS gets on the big fronts;
//! * in mixed precision, products with a block of more than 2²¹ entries in the
//!   refinement (B x is summed in one part per thread);
//! * GMRES in A on a loop whose columns hold a million entries or more, those in rows
//!   outside the loop included ([`Cache::solve_once`], [`iterative::GmresPlan`]): its
//!   products are summed in parts set by the count. In Aᵀ each row of a product is
//!   summed by one thread, and the bits do not depend on the count.
//!
//! What does not: the analysis (its result is the same with any count), and the split of
//! a batch of right-hand sides over the threads (for given factors and the BLAS on one
//! thread, the parts give the bits of the whole batch). The same count gives the same
//! bits on every run, for the same sequence of calls. Callers that solve at once with
//! one factorization are not a fixed sequence: which of them first needs a rescue or the
//! f64 factors, and when a rescue becomes the starting point of later solves, depends on
//! the order they run in, and so can the last bits of what they get. With 0 the last
//! bits can differ between machines with different core counts; a program that needs the
//! same bits everywhere passes a count.
//!
//! No pool is kept anywhere else, and no work goes to rayon's global pool. The BLAS may
//! run threads of its own on the big fronts (see
//! [`platform::disable_blas_thread_control`]).
//!
//! What a factorization makes on first need inside a solve (the f64 factors of a mixed
//! precision block, a rescue) is made on a pool of its own with as many threads, started
//! for it and ended after: solves running at the same time on the factorization's pool
//! wait for it, and must not be the threads that make it. While it runs the process has
//! that many threads more, and one more when the caller is a thread of a rayon pool.
//!
//! A call made from a thread of another rayon pool (a program that calls the solver from
//! its own parallel loop) is a plain blocking call: that thread waits, and runs none of
//! its pool's jobs meanwhile. When the call splits work, the thread hands it to the
//! solver's pool from a plain thread made for the wait (rayon would otherwise have it run
//! jobs of its own pool while it waits, and one of those could call the solver again
//! where the thread already is, and wait on itself).
//!
//! # Process-wide state
//!
//! Two solvers in one process share only what belongs to the process by nature:
//!
//! * The thread count of the BLAS, one setting per process with OpenBLAS (its pthreads
//!   build: an OpenMP build is left alone, it follows `OMP_NUM_THREADS`) and with BLIS
//!   up to 0.9 (MKL's, and BLIS's from 1.0, are per thread). The solver sets it while it
//!   works and restores it ([`platform::disable_blas_thread_control`] turns that off).
//! * The vector instructions of this CPU, detected once, and the cap the feature
//!   `internals` can put on them (x86-64).
//! * The allocator setting of glibc, when the program calls
//!   [`platform::tune_allocator`].
//! * With the cargo feature `profile`: the counters and the lines of `profile::report`.
//!
//! Everything else is in values the caller holds: the analysis, with the work buffers
//! it keeps for the next factorization of its pattern (at most two per float type, each
//! at most 256 MB, freed with the analysis), the threads of a `Symbolic` or a `Cache`,
//! and what a `Cache` keeps.
//!
//! # Unsafe code
//!
//! Every array access is bounds-checked. `unsafe` is denied in the crate and allowed only
//! where another library is called: BLAS and LAPACK (each call after a check that the
//! arrays hold the sizes it passes), the thread control of the BLAS, the allocator
//! settings of the operating system, and entering the AVX variants of the crate's own
//! kernels on x86-64 after asking the CPU.
//!
#![doc = include_str!("../BLAS.md")]
// `unsafe` is for calls into other libraries: BLAS and LAPACK (`multifrontal`, `iterative`), the
// operating system and the BLAS's thread control (`platform`, `blas_threads`), and the AVX
// variants of our own kernels (`simd`). Each of those allows it where it is used; the
// compiler refuses it anywhere else in the crate.
#![deny(unsafe_code)]
#![warn(missing_docs)]

mod amd;
mod blas_threads;
mod block_triangular;
mod cache;
mod checked;
mod error;
mod factorization;
pub mod iterative;
mod least_squares;
mod matrix;
mod multifrontal;
mod options;
mod order;
pub mod platform;
#[cfg(not(feature = "profile"))]
mod profile;
#[cfg(feature = "profile")]
pub mod profile;
mod row_alignment;
mod simd;
/// Synthetic technology matrices for the unit tests. `fastlca-test-matrices` includes the same
/// file. (`dense` is used there only.)
#[cfg(test)]
#[allow(dead_code)]
mod synth {
    use crate::Csc;
    include!("synth.rs");
}
mod threads;
mod tuning;

pub use cache::{Cache, CacheConfig, Gmres, SolvedBy};
pub use error::Error;
pub use factorization::{Factorization, Symbolic};
pub use matrix::Csc;
pub use options::{Options, Precision};
#[cfg(feature = "internals")]
pub use tuning::Tuning;

// The example of the README, compiled and run as a doc test.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

/// Parts of the private modules, for benchmarks and the crate's own tests:
/// the factorization under the check, the ordering, the thread control of the BLAS, the
/// cap on the vector level. (The timers are the feature `profile`.)
///
/// Outside semantic versioning. Anything here can change or go in any release, and none
/// of it validates its input the way the public interface does.
#[cfg(feature = "internals")]
pub mod internals {
    pub use crate::block_triangular::{BtfLu, BtfSymbolic};

    /// Approximate minimum degree ordering.
    pub mod amd {
        pub use crate::amd::order;
    }

    /// Thread control of the BLAS.
    pub mod blas_threads {
        pub use crate::blas_threads::{
            BlasThreadsGuard, allow_threads, control_interface, current_threads, hold_to_one_thread,
        };
    }

    /// The SIMD level of the crate's own kernels.
    pub mod simd {
        pub use crate::simd::{Level, cap, level_name};
    }
}
