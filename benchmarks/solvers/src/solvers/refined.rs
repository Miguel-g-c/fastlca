//! One step of iterative refinement around a solver that has none.

use super::LuSolver;
use fastlca_solver::Csc;

/// Another solver, with one step of refinement after each of its solves: it solves for the
/// residual with the same factors and adds the result, all in double precision. One step is
/// enough for a small backward error when the factors are not too bad (Skeel, 1980).
pub struct Refined(Box<dyn LuSolver>);

impl Refined {
    pub fn new(solver: Box<dyn LuSolver>) -> Self {
        Refined(solver)
    }
}

impl LuSolver for Refined {
    fn load_pattern(&mut self, a: &Csc) {
        self.0.load_pattern(a);
    }
    fn analyze(&mut self, a: &Csc) {
        self.0.analyze(a);
    }
    fn factor(&mut self, a: &Csc) {
        self.0.factor(a);
    }
    fn refactor(&mut self, a: &Csc) {
        self.0.refactor(a);
    }
    fn lu_nnz(&self) -> usize {
        self.0.lu_nnz()
    }
    fn solve(&self, a: &Csc, b: &mut [f64], k: usize, transpose: bool) {
        let n = a.n();
        let mut residual = b.to_vec();
        self.0.solve(a, b, k, transpose);
        for (x, r) in b.chunks_exact(n).zip(residual.chunks_exact_mut(n)) {
            subtract_product(a, x, r, transpose);
        }
        self.0.solve(a, &mut residual, k, transpose);
        for (x, correction) in b.iter_mut().zip(&residual) {
            *x += correction;
        }
    }
    fn per_thread(&self, a: &Csc) -> Option<Box<dyn LuSolver>> {
        self.0.per_thread(a).map(|own| Box::new(Refined(own)) as Box<dyn LuSolver>)
    }
    fn rhs_order(&self) -> Option<Vec<usize>> {
        self.0.rhs_order()
    }
    fn error(&self) -> Option<String> {
        self.0.error()
    }
}

/// r -= A x, or r -= Aᵀ x.
fn subtract_product(a: &Csc, x: &[f64], r: &mut [f64], transpose: bool) {
    for j in 0..a.n() {
        let entries = a.colptr()[j]..a.colptr()[j + 1];
        let column = a.rowidx()[entries.clone()].iter().zip(&a.values()[entries]);
        if transpose {
            r[j] -= column.map(|(&i, v)| v * x[i]).sum::<f64>();
        } else {
            column.for_each(|(&i, v)| r[i] -= v * x[j]);
        }
    }
}
