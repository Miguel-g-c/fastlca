//! Fill-reducing ordering of a cyclic block: the order its columns are eliminated in.
//!
//! AMD (approximate minimum degree) on the pattern of B + Bᵀ: [`crate::amd`], a port of
//! the implementation of SuiteSparse.

/// AMD sets aside, and orders last, every row with more than `AMD_DENSE` · √m entries.
/// A low threshold takes the hub rows out early: on large process databases the ordering
/// is faster than with AMD's default (10), at the same fill. On the synthetic process
/// databases of `synth.rs` the analysis gets steadily faster from 10 down to 1, and the
/// fill stays within a few percent.
const AMD_DENSE: f64 = 1.0;

/// Elimination order of the m × m pattern given in compressed columns (`colptr`, `rowidx`):
/// position k of the result is the column eliminated k-th. An error for a block too large
/// for AMD's 32-bit integers.
pub(crate) fn fill_reducing(
    m: usize,
    colptr: &[usize],
    rowidx: &[usize],
) -> Result<Vec<usize>, String> {
    crate::amd::order(m, colptr, rowidx, AMD_DENSE, true)
}
