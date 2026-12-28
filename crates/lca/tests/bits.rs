//! Bit probe of the Monte Carlo: one line per run with a hash of the bits of its scores
//! (see crates/solver/tests/bits.rs). Ignored by default:
//!
//! ```text
//! VECLIB_MAXIMUM_THREADS=1 cargo test --release -p fastlca --test bits -- --ignored --nocapture --test-threads=1
//! ```

use fastlca::solver::{Options, Precision, Symbolic};
use fastlca::{Lognormal, monte_carlo};
use fastlca_test_matrices as test_matrices;

#[test]
#[ignore]
fn monte_carlo_bits() {
    for (name, a, sigma) in [
        ("eco1500", test_matrices::eco(1500, 76, &test_matrices::EcoParams::default()), 0.2),
        // draws this far from the mean values make GMRES decline: the LU of each thread
        ("eco3000", test_matrices::eco(3000, 81, &test_matrices::EcoParams::default()), 1.5),
    ] {
        let n = a.n();
        // every off-diagonal entry is uncertain
        let index: Vec<u32> = (0..a.nnz() as u32)
            .filter(|&p| {
                a.rowidx()[p as usize] != a.colptr().partition_point(|&c| c <= p as usize) - 1
            })
            .collect();
        let scale = vec![sigma; index.len()];
        let unc = Lognormal::new(&index, &scale).unwrap();
        let mut demand = vec![0f64; n];
        demand[n / 3] = 1.0;
        let weights: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
        for (prec, threads) in [(Precision::F64, 1), (Precision::F64, 3), (Precision::Mixed, 1)] {
            let sym = Symbolic::new(&a, &Options::new(prec)).unwrap();
            let (scores, stats) =
                monte_carlo(&a, &unc, &demand, &weights, 24, 5, threads, &sym).unwrap();
            let mut h: u64 = 0xcbf29ce484222325;
            for v in &scores {
                h ^= v.to_bits();
                h = h.wrapping_mul(0x100000001b3);
            }
            println!(
                "BITS {name} {prec:?} x{threads} monte_carlo lu={} {h:016x}",
                stats.lu_fallbacks
            );
        }
    }
}
