//! The least-squares problem of a GMRES cycle, written once for the GMRES loops of the
//! solver.
//!
//! A cycle that has made k steps moves the iterate by the combination y of its k
//! directions that leaves the smallest residual: y minimizes ‖β e₁ − H y‖, where H is the
//! (k + 1) × k Hessenberg matrix of the orthogonalization coefficients and β the norm of
//! the residual the cycle started from. Givens rotations turn H into a triangle R, one
//! column at a time as the cycle makes them: a new column takes the rotations of the
//! columns before it, then one of its own, which zeroes its entry below the diagonal. The
//! same rotations turn β e₁ into g. Then R y = g gives y by back substitution, and the
//! entry of g below the last row of R is, in absolute value, the norm of the residual
//! that y leaves: a cycle reads its progress there without forming the iterate.
//!
//! The loops differ in everything around this (the basis, the orthogonalization, the
//! preconditioner, when to stop), so each fills the columns itself.
//!
//! (h, g, cs and sn keep the names of Saad, Iterative Methods for Sparse Linear Systems,
//! 2nd ed., 2003, section 6.5.3)

/// The least-squares problem of a cycle of at most m steps.
pub(crate) struct LeastSquares {
    /// Rows of the Hessenberg matrix: m + 1.
    rows: usize,
    /// The Hessenberg matrix by columns, (m + 1) × m. A column that was rotated holds its
    /// column of R.
    h: Vec<f64>,
    /// The rotation of each column: its cosine and its sine.
    cs: Vec<f64>,
    sn: Vec<f64>,
    /// β e₁ after the rotations so far.
    g: Vec<f64>,
}

impl LeastSquares {
    /// For cycles of at most `m` steps. Every entry of the Hessenberg matrix is zero.
    pub(crate) fn new(m: usize) -> LeastSquares {
        LeastSquares {
            rows: m + 1,
            h: vec![0f64; (m + 1) * m],
            cs: vec![0f64; m],
            sn: vec![0f64; m],
            g: vec![0f64; m + 1],
        }
    }

    /// Starts a cycle from a residual of norm `beta`. The columns of the cycle before stay
    /// as they are: only a caller that adds to a column, instead of writing it, needs a
    /// new `LeastSquares` for each cycle.
    pub(crate) fn start(&mut self, beta: f64) {
        self.g[0] = beta;
    }

    /// Column `k` of the Hessenberg matrix, where the caller puts the coefficients of step
    /// `k` (entries 0 to k + 1) before [`rotate_column`](Self::rotate_column).
    pub(crate) fn column_mut(&mut self, k: usize) -> &mut [f64] {
        &mut self.h[k * self.rows..(k + 1) * self.rows]
    }

    /// Takes column `k` into the triangle, once the columns before it are there: applies
    /// their rotations to it, then the rotation that zeroes its entry below the diagonal,
    /// to the column and to g. Returns the diagonal entry of R this leaves, the norm of
    /// the two entries the new rotation combined. At zero the column brought no new
    /// direction: its rotation is not a number, and neither is g from row `k` on, so no
    /// column can follow it. The columns before it are as they were, and
    /// [`solve`](Self::solve) still gives the combination of those `k` steps. A caller
    /// that can meet such a column tests the value.
    pub(crate) fn rotate_column(&mut self, k: usize) -> f64 {
        let h_column = &mut self.h[k * self.rows..(k + 1) * self.rows];
        let (cs, sn, g) = (&mut self.cs, &mut self.sn, &mut self.g);
        for i in 0..k {
            let t = cs[i] * h_column[i] + sn[i] * h_column[i + 1];
            h_column[i + 1] = -sn[i] * h_column[i] + cs[i] * h_column[i + 1];
            h_column[i] = t;
        }
        let rotation_norm = (h_column[k] * h_column[k] + h_column[k + 1] * h_column[k + 1]).sqrt();
        cs[k] = h_column[k] / rotation_norm;
        sn[k] = h_column[k + 1] / rotation_norm;
        h_column[k] = rotation_norm;
        h_column[k + 1] = 0.0;
        g[k + 1] = -sn[k] * g[k];
        g[k] *= cs[k];
        rotation_norm
    }

    /// The norm of the residual that the best combination of the first `k` directions
    /// leaves, once `k` columns are in the triangle.
    pub(crate) fn residual_estimate(&self, k: usize) -> f64 {
        self.g[k].abs()
    }

    /// The best combination of the first `y.len()` directions, into `y`: R y = g by back
    /// substitution.
    pub(crate) fn solve(&self, y: &mut [f64]) {
        let krylov_dimension = y.len();
        for i in (0..krylov_dimension).rev() {
            let mut t = self.g[i];
            for j in i + 1..krylov_dimension {
                t -= self.h[j * self.rows + i] * y[j];
            }
            y[i] = t / self.h[i * self.rows + i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::LeastSquares;

    /// Two steps on a Hessenberg matrix small enough to check by hand: the y of the
    /// rotations leaves a residual orthogonal to both columns (so no other y leaves a
    /// smaller one), and the estimate is the norm of that residual.
    #[test]
    fn the_rotations_give_the_combination_of_smallest_residual() {
        let (beta, columns) = (10.0, [[3.0, 4.0, 0.0], [1.0, 2.0, 2.0]]);
        let mut least_squares = LeastSquares::new(2);
        least_squares.start(beta);
        for (k, column) in columns.iter().enumerate() {
            least_squares.column_mut(k)[..k + 2].copy_from_slice(&column[..k + 2]);
            let diagonal = least_squares.rotate_column(k);
            if k == 0 {
                // (3, 4) rotates to (5, 0), and beta e₁ to (6, -8)
                assert_eq!((diagonal, least_squares.residual_estimate(1)), (5.0, 8.0));
            }
        }
        let mut y = [0.0; 2];
        least_squares.solve(&mut y);
        let residual: Vec<f64> = (0..3)
            .map(|i| if i == 0 { beta } else { 0.0 } - columns[0][i] * y[0] - columns[1][i] * y[1])
            .collect();
        for column in &columns {
            let projection: f64 = column.iter().zip(&residual).map(|(h, r)| h * r).sum();
            assert!(
                projection.abs() < 1e-13,
                "the residual {residual:?} against the column {column:?}: {projection:e}"
            );
        }
        let norm = residual.iter().map(|r| r * r).sum::<f64>().sqrt();
        assert!(
            (least_squares.residual_estimate(2) - norm).abs() < 1e-13,
            "estimate {} for a residual of norm {norm}",
            least_squares.residual_estimate(2)
        );
    }

    /// A column that brings no direction ends a cycle with the steps before it: the
    /// rotation returns zero, and the combination of those steps keeps its bits.
    #[test]
    fn a_column_without_a_direction_leaves_the_steps_before_it() {
        let mut least_squares = LeastSquares::new(3);
        least_squares.start(10.0);
        for (k, column) in [[3.0, 4.0, 0.0], [1.0, 2.0, 2.0]].iter().enumerate() {
            least_squares.column_mut(k)[..k + 2].copy_from_slice(&column[..k + 2]);
            least_squares.rotate_column(k);
        }
        let mut before = [0.0; 2];
        least_squares.solve(&mut before);
        // the third column is zeros
        assert_eq!(least_squares.rotate_column(2), 0.0);
        let mut after = [0.0; 2];
        least_squares.solve(&mut after);
        assert_eq!(before.map(f64::to_bits), after.map(f64::to_bits));
    }
}
