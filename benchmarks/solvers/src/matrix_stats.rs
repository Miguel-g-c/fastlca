//! Structural statistics of a matrix, which the commands `gen`, `stats` and `import-mtx`
//! print: they show whether a synthetic matrix has the intended shape, and what a real one
//! looks like.

use fastlca_solver::Csc;
use fastlca_test_matrices::scc;

/// Structural statistics used to check that a synthetic matrix has the intended shape.
pub struct Stats {
    /// Rows, which is the number of columns.
    pub n: usize,
    /// Stored entries.
    pub nnz: usize,
    /// Stored entries per column, on average.
    pub nnz_per_col: f64,
    /// Entries of the fullest column.
    pub max_col_nnz: usize,
    /// Entries of the fullest row.
    pub max_row_nnz: usize,
    /// Entries of the row at the 99th percentile of the row counts.
    pub p99_row_nnz: usize,
    /// Rows of the largest strongly connected component (see [`scc`]).
    pub largest_scc: usize,
    /// Number of strongly connected components.
    pub n_scc: usize,
}

/// The [`Stats`] of `a`.
pub fn stats(a: &Csc) -> Stats {
    let n = a.n();
    let (colptr, rowidx) = (a.colptr(), a.rowidx());
    let mut row_counts = vec![0usize; n];
    let mut max_col = 0;
    for j in 0..n {
        max_col = max_col.max(colptr[j + 1] - colptr[j]);
        for p in colptr[j]..colptr[j + 1] {
            row_counts[rowidx[p]] += 1;
        }
    }
    let max_row = row_counts.iter().copied().max().unwrap_or(0);
    let mut sorted = row_counts.clone();
    sorted.sort_unstable();
    let p99 = sorted.get((n as f64 * 0.99) as usize).copied().unwrap_or(0);
    let (largest_scc, n_scc) = scc(a);
    Stats {
        n,
        nnz: a.nnz(),
        nnz_per_col: if n == 0 { 0.0 } else { a.nnz() as f64 / n as f64 },
        max_col_nnz: max_col,
        max_row_nnz: max_row,
        p99_row_nnz: p99,
        largest_scc,
        n_scc,
    }
}

#[cfg(test)]
mod tests {
    use super::stats;
    use fastlca_solver::Csc;

    #[test]
    fn stats_of_an_empty_matrix() {
        let s = stats(&Csc::new(0, vec![0], vec![], vec![]).unwrap());
        assert_eq!((s.n, s.nnz, s.max_row_nnz, s.largest_scc), (0, 0, 0, 0));
    }
}
