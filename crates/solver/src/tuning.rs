//! Settings for experiments: thresholds and switches of the factorization that a
//! benchmark turns to measure what each buys. They travel in [`Options`](crate::Options),
//! so each solver has its own, and two solvers in one process can differ. Behind the
//! feature `internals`: without it every factorization uses the default.

/// Thresholds and switches of the factorization, for experiments (feature `internals`).
///
/// The defaults are what was measured to be best on LCA and input-output matrices, and
/// a program has no reason to change them. A benchmark does, to measure one against
/// another: it starts from the default, sets fields, and gives the result to
/// `Options::tuning`.
///
/// No setting changes what a solve guarantees: the check of solves works the same with
/// every one of them. They are not part of the stable interface: a field follows the
/// code it tunes, and goes when that code goes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tuning {
    /// A front of k pivots and r rows is eliminated by hand, with pivots on the
    /// diagonal, when k·r² is at most this. Above it the front goes through blocked LU
    /// and BLAS calls, whose overhead exceeds the work on the small fronts that make up
    /// most of an LCA matrix. Default 50,000,000. With 0 no front is eliminated by hand.
    /// A front of 768 pivots or more always goes through the blocked LU, whatever this
    /// says.
    pub small_front_flops: u64,
    /// With several threads and one front that holds more than three quarters of the
    /// work, factorize as one thread does: the fronts are eliminated one after the
    /// other, and the BLAS is held to one thread where the solver sets its thread count
    /// (a pthreads build of OpenBLAS, MKL, BLIS; Accelerate and an OpenMP build of
    /// OpenBLAS keep their own setting). Default false: the subtrees below such a front
    /// are worth sharing.
    pub sequential_root: bool,
    /// Big fronts are first eliminated without pivoting, and with partial pivoting from
    /// a copy when a pivot turns out too small. Default true. False: partial pivoting
    /// from the start.
    pub try_without_pivoting: bool,
    /// Mixed precision makes f64 factors of a block, on first need, where refining the
    /// f32 solves costs more than they do. On a dense block (an input-output table, more
    /// than 64 entries per column) that is from 8 right-hand sides in one solve, since
    /// each refinement step there costs as much as a solve. On any block it is from 32
    /// right-hand sides in one solve, or once the factorization has spent 32 refinement
    /// passes. Default true. False: such solves are refined like any other. (A block on
    /// which refinement stops converging gets f64 factors either way.)
    pub promote_to_f64: bool,
    /// In a solve with several right-hand sides, supernodes with at most this many pivot
    /// columns take the hand-written kernels instead of two BLAS calls. Default 16. With
    /// 0 every supernode goes through the BLAS.
    pub hand_kernel_columns: usize,
    /// Linux: ask for transparent huge pages under the buffer of a front of 4 MB or more.
    /// Default true.
    pub huge_pages: bool,
}

impl Default for Tuning {
    fn default() -> Self {
        Tuning {
            small_front_flops: 50_000_000,
            sequential_root: false,
            try_without_pivoting: true,
            promote_to_f64: true,
            hand_kernel_columns: 16,
            huge_pages: true,
        }
    }
}
