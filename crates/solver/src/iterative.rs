//! Solves without a new factorization: GMRES, with two kinds of preconditioner.
//!
//! With no factors at all ([`GmresPlan`]). A technology matrix A = I − Z of a
//! productive economy has, after diagonal (unit) scaling, a spectral radius of Z below
//! one, and most of it is acyclic (supply chains), so GMRES preconditioned by
//! Gauss–Seidel in supply-chain order reaches f64 accuracy in a few dozen matrix-vector
//! products: far cheaper than an LU factorization when only one demand vector is needed
//! and the factors would be thrown away. The solve declines when its error stops
//! halving (see [`GmresPlan::solve`]); the caller then factors.
//!
//! With the factors of a nearby matrix
//! ([`Factorization::solve_perturbed`](crate::Factorization::solve_perturbed),
//! [`solve_perturbed_batch`](crate::Factorization::solve_perturbed_batch)). A Monte
//! Carlo draw or a parameter change keeps the sparsity pattern and moves the values a
//! little, so the factors of an earlier matrix are a preconditioner good enough to skip
//! a new factorization.
//!
//! The two kinds do not share their GMRES loop, because their costs are opposite. With no
//! factors the preconditioner costs about as much as one product and the solve takes
//! dozens of products, so the work is the orthogonalization of a long basis: the basis is
//! one array for BLAS, and the rules that end the solve are there to give up early, since
//! every product of a solve that declines is paid on top of the factorization that
//! follows. With the factors of a nearby matrix every iteration costs a full solve with
//! them and a handful is enough, so the work is those solves: that loop (`perturbed`)
//! counts them, starts with refinement steps, which need no basis, and keeps the
//! preconditioned vectors, so that the end of a cycle costs no solve. What the loops do
//! the same way, the small least-squares problem of a cycle, is written once
//! (`crate::least_squares`). It is outside this module because one more GMRES uses it:
//! the refinement of a mixed-precision solve, which is part of the solve of a block and
//! so below this module.
//!
//! No function here panics on an input a caller can build. What a [`GmresPlan`] cannot
//! take is an [`Error`](crate::Error): a column without a diagonal entry ([`Error::MissingDiagonal`](crate::Error::MissingDiagonal)), a
//! matrix with another pattern than the plan's, vectors of the wrong length, NaN or
//! infinity. The perturbed solves return [`Error::DimensionMismatch`](crate::Error::DimensionMismatch) for sizes that do
//! not agree. GMRES that gives up is not an error: it is expected to decline when a
//! factorization would be cheaper, and reports that as a value (`converged: false`,
//! `None`). The caller then factorizes.
use crate::threads::Threads;
use std::sync::Arc;

mod loop_gmres;
mod operator;
mod perturbed;
mod plan;
mod preconditioner;
#[cfg(feature = "internals")]
pub use perturbed::{solve_perturbed_batch_with, solve_perturbed_with};
#[cfg(not(feature = "internals"))]
pub(crate) use perturbed::{solve_perturbed_batch_with, solve_perturbed_with};

/// Outcome of a budgeted GMRES solve ([`GmresPlan::solve`]). With `converged == false`,
/// `x` is not a solution, on the rows of the loop that declined or on any other: GMRES
/// declined, and the caller factorizes.
///
/// GMRES runs on each loop of the matrix (each cycle of two rows or more, see
/// [`GmresPlan::new`]) and the rest of `x` is substituted around them (`converged` is
/// false when that leaves a value that is not finite). `matvecs` is the sum over the
/// loops, `backward_error` the largest of theirs, and `converged` is false as soon as
/// one loop declines. A loop whose part of the right-hand side is zero is skipped.
/// `max_matvecs` is the budget of each loop, so `matvecs` can exceed it. The sum adds
/// products of loops of very different sizes, so it can be several times what GMRES on
/// the largest loop alone takes. A matrix without loops, or a demand that reaches
/// none, is answered by substitution alone: `loops` and `matvecs` are 0.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
#[must_use]
pub struct GmresStats {
    /// The products with the matrix of the Arnoldi steps and the sweeps of the
    /// preconditioner (see [`GmresPlan::solve`]), each counted as one, summed over the
    /// loops (see above). The residual GMRES computes after each cycle or sweep, from
    /// which it measures the error, is not counted.
    pub matvecs: usize,
    /// The componentwise backward error GMRES reached, the largest of those of the loops
    /// solved (see above); 0 when no loop ran. After a decline, the largest up to and with
    /// the loop that declined, the value that loop reached; infinity when there is no value
    /// to report: a loop that declined without a measure of its own (a zero or non-finite
    /// diagonal value, a basis no allocation can hold, an iterate or residual that is not
    /// finite, a breakdown of the iteration), a zero or non-finite pivot of a row in no
    /// loop, or a value of `x` that is not finite after the substitution.
    pub backward_error: f64,
    /// Whether `x` was accepted: a backward error at most `tol.max(1e-13)` on every loop
    /// (see [`GmresPlan::solve`]).
    pub converged: bool,
    /// How many loops GMRES ran on: the loops whose part of the right-hand side is not
    /// zero, up to the one that declined. 0 when substitution alone gave `x` (the matrix
    /// has no loop, or the demand reaches none), which is then exact up to rounding:
    /// `matvecs` is 0 too, but `matvecs` can also be 0 after GMRES ran, when the starting
    /// `x` already solves a loop.
    pub loops: usize,
}

/// op(A) for a block of A (a loop of the matrix), read on the columns of A where they
/// are: gather form (dot products per row of op(A)) for Aᵀ, scatter form (axpy per
/// column) for A, so no transpose is ever built and no value is copied. The
/// stored vectors are the block's columns of A, whole: an entry in a row outside the block
/// has the row number `row_count()`, one past the block's own, and the vectors of a product
/// have one element more for it, which `apply` keeps out of the result.
#[derive(Clone)]
struct SparseOperator {
    /// Per stored vector: where its entries start and end among those of the matrix.
    entry_range: Vec<[u32; 2]>,
    /// Per entry of the matrix: the number in the block of its row, for the entries of
    /// the block's columns (`number_loop`). Shared by the loops of a plan and by
    /// its clones.
    block_row: Arc<Vec<u32>>,
    /// true: rows of op(A) are the stored vectors (op = Aᵀ); false: columns (op = A)
    gather: bool,
}

/// A loop's rows and how the plan reads the entries of its columns (`number_loop`).
struct NumberedLoop {
    /// The rows of the loop, ascending: its products then walk the vectors forward.
    rows: Vec<u32>,
    /// The numbers in the loop of its rows in supply-chain order, for Gauss–Seidel.
    supply_order: Vec<u32>,
    /// Per column of the loop: where its entries start and end among those of `a`.
    entry_range: Vec<[u32; 2]>,
    /// How many entries of its columns are in its rows.
    own_entries: usize,
}

/// Preconditioner of a [`GmresPlan`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preconditioner {
    /// Diagonal (unit) scaling.
    Jacobi,
    /// Gauss–Seidel in block triangular (supply-chain) order: the triangular half of
    /// P·op(A)·Pᵀ, where P orders the strongly connected components topologically. It is
    /// exact on the acyclic part of the economy, so iterations are spent only on loops.
    BtfGaussSeidel,
    /// The solver picks for each loop, from its entries per column: `Jacobi` above 64 (a
    /// dense input-output table), `BtfGaussSeidel` otherwise (a process database). The
    /// entries read are the loop's own, those whose row and column are both in it (see
    /// [`GmresPlan::new`]).
    Auto,
}

/// Triangular half of P·op(A)·Pᵀ for the block of a `SparseOperator`, where P orders its rows in
/// supply-chain order: by columns in that order, with its values copied from the matrix at
/// each solve (`fill`).
#[derive(Clone)]
struct GaussSeidelTriangle {
    /// The block's rows in supply-chain order (position -> row).
    order: Vec<u32>,
    /// By position: where the diagonal entry is among the values of the matrix.
    diagonal_entry: Vec<u32>,
    diagonal: Vec<f64>,
    /// By position: where the entries of its column start in `row` and `vals`.
    column_start: Vec<u32>,
    /// Rows of the block (not positions).
    row: Vec<u32>,
    /// Where each entry is among the values of the matrix.
    entry: Vec<u32>,
    vals: Vec<f64>,
    upper: bool,
}

/// The pattern-dependent part of the solve, built once and reused for every matrix with
/// the same pattern, e.g. Monte Carlo draws: the strongly connected blocks of the supply
/// graph in supply-chain order, and for each loop its operator and preconditioner. A solve
/// reads the values of the matrix where they are; only Gauss–Seidel copies those of its
/// triangular factor.
///
/// In supply-chain order A is block upper triangular. The blocks are solved one after the
/// other (A x = b from the last, Aᵀ x = b from the first), each on a right-hand side that
/// holds the contribution of those solved before it: a block of one row is a division, a
/// loop (a cycle of two rows or more) a GMRES of its own. Vectors and products of an
/// iteration have the size of its loop: a part of the rows on a process database, all of
/// them on a matrix that is one loop.
#[derive(Clone)]
pub struct GmresPlan {
    n: usize,
    nnz: usize,
    transpose: bool,
    /// Where the diagonal entry of each column is among the values of the matrix.
    diagonal_entry: Vec<u32>,
    /// The strongly connected blocks of the supply graph, in supply-chain order.
    blocks: Vec<Block>,
    /// The block of each row, its index in `blocks`.
    block_of_row: Vec<u32>,
    /// The pattern of the matrix the plan was made for, which `solve` compares with
    /// (shared with the clones).
    pattern: Arc<Pattern>,
    /// Whether a solve scans its inputs for NaN and infinity (`set_check_finite`).
    check_finite: bool,
}

/// The sparsity pattern of a matrix: its column pointers and row indices.
struct Pattern {
    colptr: Vec<usize>,
    rowidx: Vec<usize>,
}

/// A strongly connected block of the supply graph.
#[derive(Clone)]
enum Block {
    /// A row in no cycle: a division.
    Single(u32),
    /// A cycle of two rows or more: a GMRES of its own.
    Loop(Box<LoopGmres>),
}

/// A loop and its GMRES: the operator on the values of the whole matrix, with the loop's
/// rows in the order of the matrix, and its preconditioner.
#[derive(Clone)]
struct LoopGmres {
    /// The rows of the loop, ascending.
    rows: Vec<u32>,
    /// Whether no column of the loop has an entry outside it: no other block then changes
    /// the loop's right-hand side or is changed by its solution.
    closed: bool,
    /// the parts of a product, one per task (`SparseOperator::chunks`), and the threads they run on
    chunks: Vec<(usize, usize)>,
    threads: Threads,
    op: SparseOperator,
    gauss_seidel: Option<GaussSeidelTriangle>,
    /// Where the diagonal entry of each of its columns is among the values of the matrix.
    diagonal_entry: Vec<u32>,
}
