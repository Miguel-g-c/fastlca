//! Timing of `monte_carlo` with GMRES. Ignored by default:
//!
//! ```text
//! VECLIB_MAXIMUM_THREADS=1 PROBE_MATRIX=/path/to/matrix.csc \
//!     cargo test --release -p fastlca --test timing -- --ignored --nocapture --test-threads=1
//! ```
//!
//! Without PROBE_MATRIX the matrix is the synthetic eco(4000). Every off-diagonal entry is
//! lognormal with the scale PROBE_SIGMA (default 0.05), so that GMRES answers the draws.
//! Prints one line per run, `SAMPLE <matrix> <case> <ms>`, so that a script can run two
//! builds in turn and take the best and the median. PROBE_REPS runs (default 3), after
//! one untimed. PROBE_CHECK_FINITE=0 turns the scans for NaN and infinity off
//! (`Options::check_finite`).

use fastlca::solver::{Options, Precision, Symbolic};
use fastlca::{Lognormal, monte_carlo};
use std::time::Instant;

fn env<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

#[test]
#[ignore]
fn monte_carlo_with_gmres() {
    let (name, a) = match std::env::var("PROBE_MATRIX") {
        Ok(path) if !path.is_empty() => {
            let path = std::path::Path::new(&path);
            (
                path.file_stem().unwrap().to_string_lossy().into_owned(),
                fastlca_test_matrices::read_binary(path).unwrap(),
            )
        }
        _ => (
            "eco4000".into(),
            fastlca_test_matrices::eco(4000, 7, &fastlca_test_matrices::EcoParams::default()),
        ),
    };
    let n = a.n();
    let (reps, draws, sigma) =
        (env("PROBE_REPS", 3usize), env("PROBE_DRAWS", 100usize), env("PROBE_SIGMA", 0.05f64));
    let col = |p: usize| a.colptr().partition_point(|&c| c <= p) - 1;
    let index: Vec<u32> =
        (0..a.nnz()).filter(|&p| a.rowidx()[p] != col(p)).map(|p| p as u32).collect();
    let scale = vec![sigma; index.len()];
    let unc = Lognormal::new(&index, &scale).unwrap();
    // a demand of every product, so that the loops of the economy are reached
    let demand = vec![1f64; n];
    let weights: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
    let check_finite = std::env::var("PROBE_CHECK_FINITE").map_or(true, |v| v != "0");
    let sym = Symbolic::new(&a, &Options::new(Precision::F64).check_finite(check_finite)).unwrap();
    for threads in [1usize, 4] {
        for rep in 0..=reps {
            let t = Instant::now();
            let (_, stats) =
                monte_carlo(&a, &unc, &demand, &weights, draws, 5, threads, &sym).unwrap();
            let el = t.elapsed().as_secs_f64() * 1e3;
            if rep == 0 {
                println!(
                    "{name}: {draws} draws, sigma {sigma}, {threads} threads, LU fallbacks {}, products {}",
                    stats.lu_fallbacks, stats.matvecs
                );
            } else {
                println!("SAMPLE {name} monte_carlo_x{threads} {el:.3}");
            }
        }
    }
}
