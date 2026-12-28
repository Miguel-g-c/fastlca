//! `monte_carlo` sends no work to rayon's global pool: its draws run on a pool of its
//! own, and the solver's work on the threads of the analysis.
//!
//! A process of its own (this file has one test), as crates/solver/tests/global_pool.rs:
//! the global pool is made first with threads that never take work, and a run that does
//! not end in time fails the test.

use fastlca::solver::{Cache, Csc, Options, Precision, Symbolic};
use fastlca::{Lognormal, monte_carlo};
use fastlca_test_matrices as test_matrices;
use std::sync::mpsc;
use std::time::Duration;

/// How long a run may take (a debug build analyzes dense(1600) in a few seconds).
const RUN: Duration = Duration::from_secs(120);

/// Every off-diagonal entry uncertain, with `sigma`; 16 draws.
fn draws(a: &Csc, sigma: f64, threads: usize, sym: &Symbolic) -> Vec<f64> {
    let n = a.n();
    let index: Vec<u32> = (0..a.nnz() as u32)
        .filter(|&p| a.rowidx()[p as usize] != a.colptr().partition_point(|&c| c <= p as usize) - 1)
        .collect();
    let scale = vec![sigma; index.len()];
    let unc = Lognormal::new(&index, &scale).unwrap();
    let mut demand = vec![0f64; n];
    demand[n / 3] = 1.0;
    let weights = vec![1f64; n];
    monte_carlo(a, &unc, &demand, &weights, 16, 5, threads, sym).unwrap().0
}

#[test]
fn monte_carlo_sends_no_work_to_rayons_global_pool() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .start_handler(|_| {
            loop {
                std::thread::park();
            }
        })
        .build_global()
        .expect("nothing made the global pool before this test");
    // draws that GMRES answers (dense), and draws far from the mean that need the LU of
    // each thread (eco)
    let cases = [
        ("dense(1600)", test_matrices::dense(1600, 0.9, 61), 0.2),
        ("eco(3000)", test_matrices::eco(3000, 81, &test_matrices::EcoParams::default()), 1.5),
    ];
    for (name, a, sigma) in cases {
        for threads in [1usize, 4] {
            let a = a.clone();
            let (tx, rx) = mpsc::channel();
            std::thread::spawn(move || {
                // an analysis of its own, and one from a cache, with the draws' thread count
                let opts = Options::new(Precision::Mixed).threads(threads);
                let sym = Symbolic::new(&a, &opts).unwrap();
                let first = draws(&a, sigma, threads, &sym);
                let (cached, _) = Cache::new().analyze(&a, &opts).unwrap();
                let second = draws(&a, sigma, threads, &cached);
                tx.send(first.iter().zip(&second).all(|(x, y)| x.to_bits() == y.to_bits()))
                    .unwrap();
            });
            match rx.recv_timeout(RUN) {
                Ok(same) => {
                    assert!(same, "{name}, {threads} threads: two runs of the same draws differ")
                }
                Err(mpsc::RecvTimeoutError::Timeout) => panic!(
                    "{name}, {threads} threads: no answer in {RUN:?}: work reached rayon's global pool"
                ),
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    panic!("{name}, {threads} threads: the run panicked")
                }
            }
        }
    }
}
