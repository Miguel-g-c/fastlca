//! Supernodal multifrontal LU for the cyclic core of a technology matrix.
//!
//! Strategy (PARDISO-like, tuned for LCA):
//! * symmetric structure: pattern of B + Bᵀ, AMD order (done by the caller), then an
//!   elimination-tree postorder and relaxed supernodes,
//! * pivoting restricted to each supernode's diagonal block. Technology matrices are
//!   diagonal scalings of I − Z with column sums of Z below one (column diagonally
//!   dominant), where Gaussian elimination needs no pivoting; the local pivoting is a
//!   safety net,
//! * dense frontal kernels (getrf / trsm / gemm) in the BLAS and LAPACK that the build
//!   script links (on macOS Accelerate, which runs them on the matrix coprocessor),
//! * generic over precision: factor in f32 for twice the throughput and half the
//!   memory, recover f64 accuracy with iterative refinement (as in HPL-MxP).

use crate::threads::Threads;
use std::os::raw::c_int;

mod blas;
mod front_lu;
mod numeric;
mod solve;
mod symbolic;

pub use blas::Real;
pub use numeric::factor_parallel;
pub use solve::dot;
pub use symbolic::{analyze, analyze_dense};

const NONE: usize = usize::MAX;

/// Supernode: columns [first, last) in the postordered numbering, with its row
/// structure `rows` (starts with first..last).
#[derive(Clone)]
struct Supernode {
    first: usize,
    last: usize,
    rows: Vec<usize>,
    children: Vec<usize>,
    parent: usize,
    flops: f64,
    /// For the parent's front: position of each of rows[k..] inside parent.rows.
    relative_map: Vec<u32>,
    /// `relative_map` as runs of consecutive targets: (source start, target start, length),
    /// so extend-add becomes vectorized slice additions.
    relative_runs: Vec<(u32, u32, u32)>,
    /// Original entries: (position in front, column-major r×r) and source index among the block's values.
    assembly: Vec<(u32, u32)>,
}

#[derive(Clone)]
pub struct MultifrontalSymbolic {
    m: usize,
    perm: Vec<usize>, // new -> old (block-local)
    supernodes: Vec<Supernode>,
    pub n_supernodes: usize,
    pub max_front: usize,
    pub factor_entries: usize,
    pub flops: f64,
    /// The block was taken as one dense front without an ordering (`analyze_dense`).
    pub dense: bool,
}

/// What a numeric factorization gets from the factorization it is made for. The analysis
/// (`MultifrontalSymbolic`) is shared and never written.
#[derive(Clone, Copy)]
pub struct FactorContext<'a> {
    /// Set once a front refused LU without pivoting, so that the later fronts of the same
    /// values (and their f64 factors made on demand) go straight to partial pivoting.
    pub pivot_needed: &'a std::sync::atomic::AtomicBool,
    /// The experiment settings of the owner (`Options::tuning`).
    pub tuning: crate::tuning::Tuning,
    /// The threads of the owner (`Options::threads`): the subtrees, the assembly and the
    /// extend-add of big fronts are split over them.
    pub threads: &'a Threads,
    /// The buffers the analysis keeps for the backup copies of big fronts.
    pub backups: &'a BackupBuffers,
}

#[derive(Clone)]
pub struct MultifrontalFactors<T: Real> {
    /// per supernode: L panel r×k (L11\U11 in the top k×k, L21 below), col-major ld r
    l_panels: Vec<Vec<T>>,
    /// per supernode: U12 k×(r-k), col-major ld k
    u_panels: Vec<Vec<T>>,
    /// U12 by rows ((r-k) × k transposed, i.e. row t at [t·(r-k)..]) for thin wide
    /// supernodes, where single-vector solves otherwise make r−k updates of length k;
    /// empty for the others.
    u_rows: Vec<Vec<T>>,
    ipiv: Vec<Vec<c_int>>,
}

/// The buffers an analysis keeps for the backup copies of its big fronts (`FrontBackup`), so
/// that the next factorization of the pattern does not map and fault them in again: at
/// most `KEPT_BUFFERS_PER_TYPE` per float type, each at most `KEPT_BUFFER_MAX_BYTES` bytes. They go with
/// the analysis.
#[derive(Default)]
pub struct BackupBuffers {
    f64: std::sync::Mutex<Vec<KeptBuffer<f64>>>,
    f32: std::sync::Mutex<Vec<KeptBuffer<f32>>>,
}

/// A kept buffer, and whether it was asked for huge pages (`Tuning::huge_pages`): it is
/// given only to a copy that asks the same.
#[doc(hidden)]
pub struct KeptBuffer<T> {
    buffer: Vec<T>,
    huge: bool,
}

impl MultifrontalSymbolic {
    pub fn size(&self) -> usize {
        self.m
    }

    /// Debug summary of the extend-add: the entries the supernodes pass to their parents,
    /// the slice additions that carry them, and the largest update.
    pub fn extend_add_stats(&self) -> String {
        let (mut entries, mut runs, mut maxc) = (0usize, 0usize, 0usize);
        for s in &self.supernodes {
            let rc = s.relative_map.len();
            entries += rc * rc;
            runs += s.relative_runs.len() * rc;
            maxc = maxc.max(rc);
        }
        format!(
            "extend_add_entries={entries} run_ops={runs} avg_run={:.1} max_update={maxc}",
            entries as f64 / runs.max(1) as f64
        )
    }

    /// Debug summary: the heaviest supernodes as (cols, rows, gflop).
    pub fn heaviest(&self, k: usize) -> Vec<(usize, usize, f64)> {
        let mut v: Vec<(usize, usize, f64)> = self
            .supernodes
            .iter()
            .map(|s| (s.last - s.first, s.rows.len(), s.flops / 1e9))
            .collect();
        v.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
        v.truncate(k);
        v
    }

    /// new -> old (block-local) elimination order.
    #[cfg(feature = "internals")]
    pub fn order(&self) -> &[usize] {
        &self.perm
    }
}
