//! The solvers under test, by name: `make` gives the solver a name stands for, fastLCA's
//! own or a uniform wrapper over another LU solver. Each family of wrappers is in its own
//! file.

use faer::Par;
use fastlca_solver::Csc;

use crate::interface::FastLca;
pub use crate::interface::LuSolver;
use fastlca_solver::{Options, Precision};

mod faer_lu;
#[cfg(dense_lapack)]
mod lapack;
#[cfg(mkl_pardiso)]
mod pardiso;
mod refined;
pub mod suitesparse;

pub use faer_lu::FaerLu;
pub use refined::Refined;
pub use suitesparse::{AmdInfo, Klu, Umfpack, suitesparse_amd};

/// The names `make` knows in this build. The name of a library alone has its default settings
/// (`fastlca-f64` for fastLCA). The others change what makes the library faster, or as accurate,
/// on one of these matrices:
///
/// * `-nocheck`: fastLCA without the check of its solves (also `fastlca-mixed-nocheck`).
/// * `-symmetric` and `-unsymmetric`: the strategy of UMFPACK, which chooses one itself by
///   default. `-irstep0` and `-irstep1`: its steps of refinement, up to 2 by default.
/// * `-unscaled`: KLU without the scaling of the rows and the check of the input.
/// * `-refined`: one step of refinement after each solve, made by [`Refined`]. KLU and faer have
///   none of their own, and LAPACK's also computes error bounds.
pub const NAMES: &[&str] = &[
    "fastlca-f64",
    "fastlca-f64-nocheck",
    "fastlca-mixed",
    "umfpack",
    "umfpack-symmetric-irstep0",
    "umfpack-symmetric-irstep1",
    "umfpack-unsymmetric-irstep0",
    "umfpack-unsymmetric-irstep1",
    "klu",
    "klu-refined",
    "klu-unscaled",
    "klu-unscaled-refined",
    "faer",
    "faer-refined",
    #[cfg(dense_lapack)]
    "lapack",
    #[cfg(dense_lapack)]
    "lapack-refined",
    #[cfg(mkl_pardiso)]
    "pardiso",
];

/// The options of fastLCA's solvers, by name; None for any other solver.
pub fn options(name: &str, threads: usize) -> Option<Options> {
    let (base, check) = match name.strip_suffix("-nocheck") {
        Some(base) => (base, false),
        None => (name, true),
    };
    let precision = match base {
        "fastlca-f64" => Precision::F64,
        "fastlca-mixed" => Precision::Mixed,
        _ => return None,
    };
    Some(Options::new(precision).threads(threads).check(check))
}

/// The solver of this name, with the pattern of `a` in the form it asks for.
pub fn make(name: &str, threads: usize, a: &Csc) -> Box<dyn LuSolver> {
    let mut solver = by_name(name, threads);
    solver.load_pattern(a);
    solver
}

fn by_name(name: &str, threads: usize) -> Box<dyn LuSolver> {
    if let Some(opts) = options(name, threads) {
        return Box::new(FastLca::new(opts));
    }
    if let Some(base) = name.strip_suffix("-refined") {
        return Box::new(Refined::new(by_name(base, threads)));
    }
    match name {
        "umfpack" => Box::new(Umfpack::new()),
        "umfpack-symmetric-irstep0" => Box::new(Umfpack::with(true, 0)),
        "umfpack-symmetric-irstep1" => Box::new(Umfpack::with(true, 1)),
        "umfpack-unsymmetric-irstep0" => Box::new(Umfpack::with(false, 0)),
        "umfpack-unsymmetric-irstep1" => Box::new(Umfpack::with(false, 1)),
        "klu" => Box::new(Klu::new()),
        "klu-unscaled" => Box::new(Klu::unscaled()),
        "faer" => Box::new(FaerLu::new(if threads > 1 { Par::rayon(threads) } else { Par::Seq })),
        #[cfg(dense_lapack)]
        "lapack" => Box::new(lapack::DenseLapack::new()),
        #[cfg(mkl_pardiso)]
        "pardiso" => Box::new(pardiso::Pardiso::new()),
        _ => panic!("unknown solver {name}"),
    }
}
