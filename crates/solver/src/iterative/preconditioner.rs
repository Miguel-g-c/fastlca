//! The preconditioner of a loop: which of Jacobi and Gauss–Seidel `Auto` takes, and the
//! triangle Gauss–Seidel solves with.

use super::{GaussSeidelTriangle, Preconditioner, SparseOperator};

/// The entries per column above which [`Preconditioner::Auto`] picks Jacobi.
const JACOBI_ABOVE_ENTRIES_PER_COLUMN: usize = 64;

impl Preconditioner {
    /// The preconditioner this stands for on a matrix, or a block of one, of `rows` rows
    /// and `entries` entries. `Auto` picks Gauss–Seidel in supply-chain order for sparse
    /// process matrices, Jacobi for dense input-output tables, where the triangular solve
    /// is sequential and costs more than the iterations it saves.
    pub(super) fn resolve(self, entries: usize, rows: usize) -> Preconditioner {
        match self {
            Preconditioner::Auto if entries > JACOBI_ABOVE_ENTRIES_PER_COLUMN * rows => {
                Preconditioner::Jacobi
            }
            Preconditioner::Auto => Preconditioner::BtfGaussSeidel,
            explicit => explicit,
        }
    }
}

impl GaussSeidelTriangle {
    /// For the block of `op`, with an entry on every diagonal (the plan checked), in the
    /// supply-chain order `order` of its rows. Entries in rows outside the block are left
    /// out.
    pub(super) fn new(op: &SparseOperator, order: Vec<u32>) -> GaussSeidelTriangle {
        let n = order.len();
        let transpose = op.gather;
        let mut position = vec![0u32; n];
        for (p, &i) in order.iter().enumerate() {
            position[i as usize] = p as u32;
        }
        // op = A: keep position(i) < position(j) (block upper); op = Aᵀ: entry (j, i), keep position(j) > position(i)
        let upper = !transpose;
        let mut diagonal_entry = vec![u32::MAX; n];
        let mut count = vec![0u32; n + 1];
        // (a row number of n is outside the block)
        let keep = |i: usize, j: usize| i != n && position[i] < position[j];
        for j in 0..n {
            for p in op.entry_range[j][0]..op.entry_range[j][1] {
                let i = op.block_row[p as usize] as usize;
                if i == j {
                    diagonal_entry[position[j] as usize] = p;
                } else if keep(i, j) {
                    // op column: A → column position(j); Aᵀ → column position(i)
                    let c = if transpose { position[i] } else { position[j] } as usize;
                    count[c + 1] += 1;
                }
            }
        }
        debug_assert!(
            !diagonal_entry.contains(&u32::MAX),
            "GaussSeidelTriangle::new: a column without its diagonal entry"
        );
        for c in 0..n {
            count[c + 1] += count[c];
        }
        let column_start = count.clone();
        let nnz = count[n] as usize;
        let mut row = vec![0u32; nnz];
        let mut entry = vec![0u32; nnz];
        for j in 0..n {
            for p in op.entry_range[j][0]..op.entry_range[j][1] {
                let i = op.block_row[p as usize] as usize;
                if i != j && keep(i, j) {
                    let (r, c) = if transpose { (j, position[i]) } else { (i, position[j]) };
                    let q = count[c as usize] as usize;
                    count[c as usize] += 1;
                    row[q] = r as u32;
                    entry[q] = p;
                }
            }
        }
        GaussSeidelTriangle {
            order,
            diagonal_entry,
            diagonal: vec![0f64; n],
            column_start,
            row,
            entry,
            vals: vec![0f64; nnz],
            upper,
        }
    }

    /// Load the values of a matrix with the pattern this was built for. (The solve
    /// checked the diagonal before: none is zero or not finite.)
    pub(super) fn fill(&mut self, vals: &[f64]) {
        self.vals.iter_mut().zip(&self.entry).for_each(|(v, &p)| *v = vals[p as usize]);
        self.diagonal
            .iter_mut()
            .zip(&self.diagonal_entry)
            .for_each(|(v, &p)| *v = vals[p as usize]);
    }

    /// out = M⁻¹ v, in the first `v.len()` elements of `out`.
    pub(super) fn solve(&self, v: &[f64], out: &mut [f64]) {
        let n = v.len();
        out[..n].copy_from_slice(v);
        let mut step = |c: usize| {
            let i = self.order[c] as usize;
            let y = out[i] / self.diagonal[c];
            out[i] = y;
            if y != 0.0 {
                let (q0, q1) = (self.column_start[c] as usize, self.column_start[c + 1] as usize);
                for (&r, &v) in self.row[q0..q1].iter().zip(&self.vals[q0..q1]) {
                    out[r as usize] -= v * y;
                }
            }
        };
        if self.upper {
            (0..n).rev().for_each(&mut step);
        } else {
            (0..n).for_each(&mut step);
        }
    }
}
