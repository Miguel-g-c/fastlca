//! The interface every solver under test is driven through, and fastLCA behind it.
//!
//! fastLCA's own interface is typed (`Symbolic`, `Factorization`, `Result`); the other
//! solvers have a handle that is analyzed, then factorized, then solved with. The
//! benchmark runs all of them through the second shape.

use fastlca_solver::{Csc, Error, Factorization, Options, Symbolic};
use std::sync::Mutex;

/// A sparse direct solver in its three stages: `analyze` once per sparsity pattern,
/// `factor` once per set of values, `solve` once per right-hand side.
pub trait LuSolver: Send + Sync {
    /// Takes the pattern of `a` in the form the solver asks for (32-bit indices, or rows
    /// instead of columns). Before the clock: a program that uses the solver has it so.
    fn load_pattern(&mut self, _a: &Csc) {}
    /// Symbolic analysis (ordering, elimination structure), after `load_pattern`.
    fn analyze(&mut self, a: &Csc);
    /// Numeric factorization (after `analyze`).
    fn factor(&mut self, a: &Csc);
    /// Numeric factorization reusing everything that can be reused
    /// (Monte Carlo: same pattern, new values).
    fn refactor(&mut self, a: &Csc) {
        self.factor(a)
    }
    /// Non-zeros in the factors (L + U, incl. diagonal / off-diagonal blocks).
    fn lu_nnz(&self) -> usize;
    /// Solves in place for a column-major block of `k` right-hand sides, the first
    /// `a.n · k` values of `b`. Called by several threads at once, unless `per_thread` gives
    /// each its own solver. A solve that fails leaves NaN (see `error`).
    fn solve(&self, a: &Csc, b: &mut [f64], k: usize, transpose: bool);
    /// For solvers whose solve is not thread-safe: another solver with the same analysis and
    /// factors. None: the threads can share this one.
    fn per_thread(&self, _a: &Csc) -> Option<Box<dyn LuSolver>> {
        None
    }
    /// Computes the full explicit inverse from the factors by the solver's own way (dense
    /// LAPACK getri) and drops it. The seconds it took; None when the solver has no such way.
    fn native_inverse(&self) -> Option<f64> {
        None
    }
    /// Preferred order of unit right-hand sides when many columns of A⁻¹ are
    /// wanted (consecutive columns then share most of their structure).
    fn rhs_order(&self) -> Option<Vec<usize>> {
        None
    }
    /// Why the analysis or the factorization failed, or a solve since the last
    /// factorization (malformed or singular matrix, non-finite input, accuracy not
    /// reached); the solve then returned NaN.
    fn error(&self) -> Option<String> {
        None
    }
}

/// fastLCA's solver behind [`LuSolver`]: the analysis and the factorization it holds, if
/// any, and the error that explains a missing one.
pub struct FastLca {
    opts: Options,
    sym: Option<Symbolic>,
    lu: Option<Factorization>,
    error: Mutex<Option<String>>,
}

impl FastLca {
    pub fn new(opts: Options) -> FastLca {
        FastLca { opts, sym: None, lu: None, error: Mutex::new(None) }
    }

    fn set_error(&self, why: Option<String>) {
        *self.error.lock().unwrap() = why;
    }

    fn run(
        &self,
        b: &mut [f64],
        k: usize,
        solve: impl FnOnce(&Factorization, &mut [f64]) -> Result<(), Error>,
    ) {
        let Some(lu) = &self.lu else {
            b.fill(f64::NAN);
            let mut error = self.error.lock().unwrap();
            if error.is_none() {
                *error = Some("no factorization".into());
            }
            return;
        };
        match solve(lu, &mut b[..lu.n() * k]) {
            Ok(()) => {}
            // a mistake of the harness, not an outcome to report
            Err(why @ Error::DimensionMismatch { .. }) => panic!("{why}"),
            Err(why) => self.set_error(Some(why.to_string())),
        }
    }
}

impl LuSolver for FastLca {
    fn analyze(&mut self, a: &Csc) {
        self.lu = None;
        let out = Symbolic::new(a, &self.opts);
        self.set_error(out.as_ref().err().map(|why| why.to_string()));
        self.sym = out.ok();
    }

    // The first factorization allocates the factors; a later one takes the new values in
    // the memory of the one before, whether the harness calls it `factor` or `refactor`.
    fn factor(&mut self, a: &Csc) {
        let out = match (&mut self.lu, &self.sym) {
            (Some(lu), _) => lu.refactor(a),
            (None, Some(sym)) => sym.factor(a).map(|lu| self.lu = Some(lu)),
            // not analyzed: `error` already says why
            (None, None) => return,
        };
        self.set_error(out.err().map(|why| why.to_string()));
    }

    // The values alone, as a Monte Carlo does: the harness draws them into one pattern,
    // and the comparison of the pattern is not part of what its refactor timing measures.
    fn refactor(&mut self, a: &Csc) {
        match &mut self.lu {
            Some(lu) => {
                let out = lu.refactor_values(a.values());
                self.set_error(out.err().map(|why| why.to_string()));
            }
            None => self.factor(a),
        }
    }

    fn lu_nnz(&self) -> usize {
        self.lu.as_ref().map_or(0, |lu| lu.factor_nnz())
    }

    fn solve(&self, _a: &Csc, b: &mut [f64], k: usize, transpose: bool) {
        self.run(b, k, |lu, b| if transpose { lu.solve_transposed(b) } else { lu.solve(b) })
    }

    fn rhs_order(&self) -> Option<Vec<usize>> {
        self.lu.as_ref().and_then(|lu| lu.column_order())
    }

    fn error(&self) -> Option<String> {
        self.error.lock().unwrap().clone()
    }
}
