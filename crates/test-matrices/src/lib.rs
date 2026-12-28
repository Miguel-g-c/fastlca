//! Matrices for the tests and benchmarks: synthetic technology matrices and impact data,
//! the binary file of a matrix, and two measures of a matrix.
//!
//! `eco` has the shape of a large process database and `dense` is uniform random at the
//! density it is given. Both come from `crates/solver/src/synth.rs`, which the solver's
//! unit tests include too, so the two make the same matrices bit for bit. `impacts` is
//! here only.
//!
//! `read_binary` and `write_binary` are the file format of the matrices of real datasets.
//! `norm_inf` and `scc` are measures the tests and the benchmarks compare a solver with.
//! All four need only the public interface of [`fastlca_solver::Csc`], so they are kept
//! out of the solver, in the one crate that its tests, the tests of the LCA crate and the
//! benchmarks all depend on.

#![forbid(unsafe_code)]

use rand::rngs::StdRng;
use rand::{RngExt as _, SeedableRng};
use rand_distr::{Distribution, LogNormal};

mod generators {
    use fastlca_solver::Csc;
    include!("../../solver/src/synth.rs");
}
mod matrix_file;
mod measures;

pub use generators::{EcoParams, dense, eco};
pub use matrix_file::{read_binary, write_binary};
pub use measures::{norm_inf, scc};

/// Synthetic biosphere + characterization: `k` elementary flows, each process emits
/// ~15 of them (Pareto-popular flows such as CO2 dominate), each of `q` indicators
/// characterizes ~10% of the flows. Returns the q values of each process, process after
/// process. (Not the type of the LCA crate: the tests of the solver use this crate too, and
/// have to build without that one.)
pub fn impacts(n: usize, q: usize, k: usize, seed: u64) -> Vec<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    let val = LogNormal::new(0.0, 2.0).unwrap();
    let pop: Vec<f64> = (0..k).map(|i| 1.0 / (i as f64 + 1.0)).collect();
    let tot: f64 = pop.iter().sum();
    let mut cum = Vec::with_capacity(k);
    let mut s = 0.0;
    for p in &pop {
        s += p / tot;
        cum.push(s);
    }
    // C: q × k sparse-ish
    let mut c = vec![0f64; q * k];
    for f in 0..k {
        for ci in 0..q {
            if rng.random::<f64>() < 0.1 || f == 0 {
                c[f * q + ci] = val.sample(&mut rng);
            }
        }
    }
    let mut cb = vec![0f64; q * n];
    for j in 0..n {
        for _ in 0..15 {
            let u: f64 = rng.random();
            let f = cum.partition_point(|&x| x < u).min(k - 1);
            let b = val.sample(&mut rng);
            for ci in 0..q {
                cb[j * q + ci] += c[f * q + ci] * b;
            }
        }
    }
    cb
}
