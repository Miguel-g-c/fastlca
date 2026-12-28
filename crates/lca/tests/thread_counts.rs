//! `monte_carlo` with thread counts at the edges: 0 is every core, and a count above
//! `Options::MAX_THREADS` is that many (`Options::resolve_thread_count`). The scores do
//! not depend on the count.

use fastlca::solver::{Csc, Options, Precision, Symbolic};
use fastlca::{Lognormal, monte_carlo};
use fastlca_test_matrices as test_matrices;

fn scores(a: &Csc, draws: usize, threads: usize) -> Vec<u64> {
    let n = a.n();
    let index: Vec<u32> = (0..a.nnz() as u32).step_by(3).collect();
    let scale = vec![0.2; index.len()];
    let unc = Lognormal::new(&index, &scale).unwrap();
    let mut demand = vec![0f64; n];
    demand[n / 3] = 1.0;
    let weights = vec![1f64; n];
    let sym = Symbolic::new(a, &Options::new(Precision::F64)).unwrap();
    monte_carlo(a, &unc, &demand, &weights, draws, 5, threads, &sym)
        .unwrap()
        .0
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// Every core (0) with draws after the first eight; every edge with eight draws, which
/// start no thread (the first eight run on the calling thread).
#[test]
fn every_edge() {
    let a = test_matrices::eco(1000, 81, &test_matrices::EcoParams::default());
    assert_eq!(scores(&a, 16, 0), scores(&a, 16, 1));
    let one = scores(&a, 8, 1);
    for t in [0, Options::MAX_THREADS + 1, usize::MAX, 1 << 40] {
        assert_eq!(scores(&a, 8, t), one, "{t} threads");
    }
}

/// `usize::MAX` threads with draws after the first eight: 1024 started.
#[test]
#[ignore = "starts 1024 threads"]
fn the_most_threads_start() {
    let a = test_matrices::eco(1000, 81, &test_matrices::EcoParams::default());
    assert_eq!(scores(&a, 40, usize::MAX), scores(&a, 40, 1));
}
