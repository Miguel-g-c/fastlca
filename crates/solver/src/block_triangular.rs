//! The block triangular form and the LU of its blocks.
//!
//! Technology matrices have a zero-free diagonal (every process produces its
//! reference product), so the block triangular form is just the strongly connected
//! components of the supply graph in topological order (no maximum transversal).
//! Most processes end up in 1×1 blocks that need no factorization at all. The other
//! blocks get an AMD ordering (symmetric, on the block's A + Aᵀ pattern, see `order`)
//! and are factorized:
//!   * the large ones (the cyclic core) by the multifrontal LU of `multifrontal`, whose dense
//!     kernels call the BLAS and LAPACK that the build script links;
//!   * the others by left-looking Gilbert–Peierls LU with threshold partial pivoting
//!     that prefers the diagonal (|a_jj| ≥ tol · max |a_ij|), which keeps the AMD fill
//!     estimate.
//!
//! Solves are thread-safe (workspace per call), so inverse blocks run in parallel.

use crate::error::NON_FINITE;
use crate::multifrontal::{
    BackupBuffers, FactorContext, MultifrontalFactors, MultifrontalSymbolic,
};
use crate::options::Precision;
use crate::threads::Threads;
use crate::tuning::Tuning;
use std::sync::Arc;

mod block_lu;
mod block_refinement;
mod numeric;
mod symbolic;

pub(crate) use symbolic::scc_blocks;

const NONE: usize = usize::MAX;

/// The pattern of one diagonal block (local indices 0..m): part of the analysis.
struct BlockPattern {
    m: usize,
    // block pattern (CSC, local rows) and where each value comes from in A.values
    colptr: Vec<usize>,
    rowidx: Vec<usize>,
    value_source: Vec<usize>,
    /// Analysis of the multifrontal (supernodal, BLAS-3) factorization, for large blocks.
    multifrontal: Option<MultifrontalSymbolic>,
}

/// The values and the LU factors of one diagonal block: what a factorization holds of it.
#[derive(Default)]
struct BlockFactors {
    /// The values of the block, the matrix its factors and their refinement work on.
    values: Vec<f64>,
    factors: Factors,
    /// set by `factor` when the block has no usable pivot
    singular: bool,
}

/// The factors of the values a block holds. Nothing in them outlives the values: an answer
/// depends on the matrix, not on the matrices the factorization held before.
enum Factors {
    /// By Gilbert–Peierls: a small block, or one whose multifrontal factorization met a zero
    /// pivot with these values.
    Sparse(SparseLu),
    Multifrontal(Box<Multifrontal>),
}

impl Default for Factors {
    fn default() -> Self {
        Factors::Sparse(SparseLu::default())
    }
}

/// L unit lower (diag stored first), U upper (diag stored last), with the names of CSparse's
/// `cs_lu` in lower case: Lp, Li, Lx, Up, Ui, Ux, pinv (Davis, Direct Methods for Sparse
/// Linear Systems, 2006).
#[derive(Default)]
struct SparseLu {
    lp: Vec<usize>,
    li: Vec<usize>,
    lx: Vec<f64>,
    up: Vec<usize>,
    ui: Vec<usize>,
    ux: Vec<f64>,
    pinv: Vec<usize>, // original local row -> pivot step
}

/// Multifrontal factors, by what a solve does with them.
enum Multifrontal {
    /// Solves are one pass. Also in mixed precision, for values beyond the range of f32.
    F64(MultifrontalFactors<f64>),
    /// Solves are one pass, in single precision.
    F32(MultifrontalFactors<f32>),
    /// Solves are refined in f64, or go to f64 factors made on demand.
    Mixed(MixedFactors),
}

/// The factors of a block in mixed precision, and what the solves with them learned.
struct MixedFactors {
    single: MultifrontalFactors<f32>,
    /// The f64 factors, made by the first solve that needs them (`Block::f64_on_demand`).
    /// Some(None): the values have no usable pivot in f64 either.
    double: std::sync::OnceLock<Option<MultifrontalFactors<f64>>>,
    /// Refinement with the f32 factors stopped converging on this block (badly scaled or
    /// ill-conditioned): every later solve asks for the f64 factors.
    stalled: std::sync::atomic::AtomicBool,
    /// Refinement passes beyond the first solve of each right-hand side: once they add up to
    /// the cost of f64 factors, those are made.
    spent: std::sync::atomic::AtomicUsize,
    /// What the f32 factorization learned for the one in f64 (see
    /// `multifrontal::FactorContext`).
    pivot_needed: std::sync::atomic::AtomicBool,
    /// Largest |entry| of a dense block (`BlockPattern::is_dense`): the scale of a residual of
    /// the refinement there. 0 otherwise.
    max_abs: f64,
}

/// The factors of a block, for a solve.
enum BlockLu<'a> {
    Sparse(&'a SparseLu),
    Multifrontal(MultifrontalBlock<'a>),
}

/// A block with multifrontal factors: its analysis and its numbers.
#[derive(Clone, Copy)]
struct MultifrontalBlock<'a> {
    symbolic: &'a MultifrontalSymbolic,
    factors: &'a Multifrontal,
}

/// One diagonal block of a factorization: its pattern and its numbers.
#[derive(Clone, Copy)]
struct Block<'a> {
    pattern: &'a BlockPattern,
    factors: &'a BlockFactors,
    settings: FactorSettings<'a>,
}

/// What the blocks of a factorization are factorized with.
#[derive(Clone, Copy)]
struct FactorSettings<'a> {
    /// Pivot threshold of Gilbert–Peierls (`BtfLu::pivot_tolerance`).
    pivot_tolerance: f64,
    /// The precision of multifrontal factors (`BtfLu::core_precision`).
    core_precision: Option<Precision>,
    /// The experiment settings (`BtfLu::tuning`).
    tuning: Tuning,
    /// threads of the factorization, for its fronts, products with a big block and the f64
    /// factors made on demand
    threads: &'a Threads,
    /// the buffers the analysis keeps for the backup copies of big fronts
    backups: &'a BackupBuffers,
}

impl<'a> FactorSettings<'a> {
    /// What a multifrontal factorization on `threads` gets.
    fn context(
        &self,
        pivot_needed: &'a std::sync::atomic::AtomicBool,
        threads: &'a Threads,
    ) -> FactorContext<'a> {
        FactorContext { pivot_needed, tuning: self.tuning, threads, backups: self.backups }
    }
}

/// A dense block (average non-zeros per column above this) promotes mixed-precision
/// multi-RHS solves to f64 factors.
const PROMOTE_DENSITY: usize = 64;
/// ... when at least this many right-hand sides are solved at once.
const PROMOTE_RHS: usize = 8;

/// Blocks with at least this many entries multiply on several threads (`matvec_parallel`).
const PARALLEL_MATVEC_NNZ: usize = 1 << 21;

impl<'a> Block<'a> {
    /// The values the factors of the block are made from.
    #[inline(always)]
    fn values(&self) -> &'a [f64] {
        &self.factors.values
    }

    /// The pattern as two slices. The loops in `block_refinement` take them once: read
    /// through `self.pattern` inside a loop that writes a vector, they are loaded again
    /// after every write, which is slower.
    #[inline(always)]
    fn pattern_arrays(&self) -> (&'a [usize], &'a [usize]) {
        (&self.pattern.colptr, &self.pattern.rowidx)
    }

    /// The factors of the block, with the analysis of the multifrontal ones.
    #[inline(always)]
    fn lu(&self) -> BlockLu<'a> {
        match &self.factors.factors {
            Factors::Sparse(lu) => BlockLu::Sparse(lu),
            Factors::Multifrontal(factors) => BlockLu::Multifrontal(MultifrontalBlock {
                symbolic: self.pattern.multifrontal.as_ref().expect("what they were made from"),
                factors,
            }),
        }
    }
}

impl BlockPattern {
    /// Whether a product with the block costs as much as several solves (input-output tables).
    #[inline(always)]
    fn is_dense(&self) -> bool {
        self.rowidx.len() > PROMOTE_DENSITY * self.m
    }
}

/// The analysis of a matrix: its block triangular form, the pattern of every block and of
/// the entries between blocks, and the multifrontal analysis of the large blocks. It
/// depends on the pattern alone and is shared (`Arc`) by the factorizations made from
/// it. Nothing in it is written after it is made except the work buffers it lends to
/// them (`backups`), which change no result.
pub struct BtfSymbolic {
    n: usize,
    /// entries of the analyzed matrix
    nnz: usize,
    perm: Vec<usize>, // new -> orig
    starts: Vec<usize>,
    blocks: Vec<BlockPattern>, // only for blocks of size > 1 (index via block_of)
    block_of: Vec<usize>,      // block index -> index in `blocks` or NONE for singletons
    diagonal_source: Vec<usize>, // new index -> position of a_jj in the values (singletons)
    // off-diagonal-block entries, CSC by new column, new row indices
    off_colptr: Vec<usize>,
    off_rowidx: Vec<usize>,
    off_source: Vec<usize>,
    max_block: usize,
    /// The buffers the factorizations of this analysis keep for the backup copies of
    /// their big fronts (`multifrontal::BackupBuffers`): the one thing here that changes after `new`.
    /// Shared with the analyses of the rescues of those factorizations
    /// (`share_backups`).
    backups: Arc<BackupBuffers>,
}

/// A factorization: a pointer to the analysis, and the numbers. What a factorization or
/// a solve learns (`MixedFactors::stalled`, a zero pivot, ...) is here, never in the
/// analysis.
pub struct BtfLu {
    /// Pivot threshold of Gilbert–Peierls: the diagonal entry is the pivot when it is at
    /// least this fraction of the largest candidate.
    pivot_tolerance: f64,
    /// None: Gilbert–Peierls everywhere; Some(p): multifrontal for large blocks.
    core_precision: Option<Precision>,
    /// Threads for tree-parallel factorization of the multifrontal core, and the pool
    /// they are in (shared with the analysis the factorization was made from).
    threads: Threads,
    /// The experiment settings the multifrontal blocks were made with.
    tuning: Tuning,
    sym: Arc<BtfSymbolic>,
    /// The numbers of `BtfSymbolic::blocks`, in the same order.
    blocks: Vec<BlockFactors>,
    /// Values of the singletons, by new index.
    diagonal: Vec<f64>,
    /// Values of the entries between blocks (`BtfSymbolic::off_colptr`, `off_rowidx`).
    off_values: Vec<f64>,
}
