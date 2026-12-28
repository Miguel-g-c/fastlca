//! `monte_carlo` called from the jobs of another rayon pool (a program's own parallel
//! loop) is a plain blocking call: the calling thread runs none of that pool's jobs while
//! it waits for the draws.

use fastlca::solver::{Options, Precision, Symbolic};
use fastlca::{Lognormal, monte_carlo};
use fastlca_test_matrices as test_matrices;
use rayon::prelude::*;
use std::cell::Cell;

thread_local! {
    /// set while this thread is inside a call of `monte_carlo`
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

#[test]
fn a_call_from_another_pool_runs_none_of_its_jobs() {
    let a = test_matrices::eco(1000, 81, &test_matrices::EcoParams::default());
    let n = a.n();
    let index: Vec<u32> = (0..a.nnz() as u32).step_by(3).collect();
    let scale = vec![0.1; index.len()];
    let unc = Lognormal::new(&index, &scale).unwrap();
    let mut demand = vec![0f64; n];
    demand[n / 3] = 1.0;
    let weights = vec![1f64; n];
    let sym = Symbolic::new(&a, &Options::new(Precision::F64)).unwrap();
    // one host thread: the jobs it has not started wait in its own queue, where a thread
    // that waits inside rayon would find them
    let host = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let nested = host.install(|| {
        (0..4)
            .into_par_iter()
            .map(|_| {
                let nested = INSIDE.with(|c| c.get());
                INSIDE.with(|c| c.set(true));
                monte_carlo(&a, &unc, &demand, &weights, 24, 5, 2, &sym).unwrap();
                INSIDE.with(|c| c.set(false));
                nested
            })
            .filter(|&nested| nested)
            .count()
    });
    assert_eq!(
        nested, 0,
        "{nested} jobs of the host started inside a call of monte_carlo on the same thread"
    );
}
