//! faer's sparse LU, with its default settings.

use super::LuSolver;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::linalg::lu::{LuRef, NumericLu, SymbolicLu, factorize_symbolic_lu};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Conj, MatMut, Par};
use fastlca_solver::Csc;

pub struct FaerLu {
    par: Par,
    symbolic: Option<SymbolicLu<usize>>,
    numeric: NumericLu<usize, f64>,
}

impl FaerLu {
    pub fn new(par: Par) -> Self {
        // for the parts of faer that take no argument
        faer::set_global_parallelism(par);
        FaerLu { par, symbolic: None, numeric: NumericLu::new() }
    }

    fn mat<'a>(a: &'a Csc) -> SparseColMatRef<'a, usize, f64> {
        let sym = SymbolicSparseColMatRef::new_checked(a.n(), a.n(), a.colptr(), None, a.rowidx());
        SparseColMatRef::new(sym, a.values())
    }
}

impl LuSolver for FaerLu {
    fn analyze(&mut self, a: &Csc) {
        let symbolic = factorize_symbolic_lu(Self::mat(a).symbolic(), Default::default());
        self.symbolic = Some(symbolic.unwrap());
    }

    fn factor(&mut self, a: &Csc) {
        let sym = self.symbolic.as_ref().unwrap();
        let req = sym.factorize_numeric_lu_scratch::<f64>(self.par, Default::default());
        let mut mem = MemBuffer::new(req);
        sym.factorize_numeric_lu(
            &mut self.numeric,
            Self::mat(a),
            self.par,
            MemStack::new(&mut mem),
            Default::default(),
        )
        .expect("faer LU failed");
    }

    fn lu_nnz(&self) -> usize {
        // faer exposes no count, and an estimate from memory is not reliable
        0
    }

    fn solve(&self, a: &Csc, b: &mut [f64], k: usize, transpose: bool) {
        let n = a.n();
        let sym = self.symbolic.as_ref().unwrap();
        let req = sym.solve_in_place_scratch::<f64>(k, self.par);
        let mut mem = MemBuffer::new(req);
        let lu = LuRef::new_unchecked(sym, &self.numeric);
        let rhs = MatMut::from_column_major_slice_mut(b, n, k);
        if transpose {
            lu.solve_transpose_in_place_with_conj(Conj::No, rhs, self.par, MemStack::new(&mut mem));
        } else {
            lu.solve_in_place_with_conj(Conj::No, rhs, self.par, MemStack::new(&mut mem));
        }
    }
}
