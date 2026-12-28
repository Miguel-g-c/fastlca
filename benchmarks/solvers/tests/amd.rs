//! The solver orders with its own AMD, a Rust port of SuiteSparse's (crates/solver/src/amd.rs).
//! A port has one definition of right: for the same pattern and the same controls it returns
//! the permutation of the original, entry for entry. The original here is the AMD of the
//! SuiteSparse that the comparators link.

mod common;

use fastlca_benchmark::solvers::{AmdInfo, suitesparse_amd};
use fastlca_solver::Csc;
use fastlca_solver::internals::amd;
use fastlca_test_matrices as test_matrices;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{RngExt as _, SeedableRng};

/// (dense, aggressive): the solver's controls, AMD's defaults, no aggressive absorption,
/// and a negative threshold (only a row linked to every other one is dense).
const CONTROLS: [(f64, bool); 4] = [(1.0, true), (10.0, true), (1.0, false), (-1.0, true)];

/// Orders the pattern with both and fails unless the two permutations are equal. Returns
/// what SuiteSparse reported about its run.
fn same_order(
    label: &str,
    n: usize,
    colptr: &[usize],
    rowidx: &[usize],
    dense: f64,
    aggressive: bool,
) -> AmdInfo {
    let (expected, info) = suitesparse_amd(n, colptr, rowidx, dense, aggressive);
    let got = amd::order(n, colptr, rowidx, dense, aggressive).unwrap();
    if got != expected {
        let at = got.iter().zip(&expected).position(|(a, b)| a != b);
        panic!(
            "{label}, dense {dense}, aggressive {aggressive}: n = {n}, lengths {} and {}, first difference at {at:?}",
            got.len(),
            expected.len()
        );
    }
    info
}

/// A random n × n pattern, sorted and without repeats: about `mean` entries in a column
/// (a column in ten has none), `hubs` rows that most columns have, the diagonal or not.
fn random_pattern(
    rng: &mut StdRng,
    n: usize,
    mean: f64,
    hubs: usize,
    diagonal: bool,
) -> (Vec<usize>, Vec<usize>) {
    let mut colptr = vec![0];
    let mut rowidx = Vec::new();
    for j in 0..n {
        let mut col: Vec<usize> = Vec::new();
        if !rng.random_bool(0.1) {
            let p = (mean / n as f64).min(1.0);
            col.extend(
                (0..n).filter(|&i| {
                    i != j && (rng.random_bool(p) || (i < hubs && rng.random_bool(0.8)))
                }),
            );
            if diagonal {
                col.push(j);
                col.sort_unstable();
            }
        }
        rowidx.extend(col);
        colptr.push(rowidx.len());
    }
    (colptr, rowidx)
}

#[test]
fn same_order_as_suitesparse_on_lca_profiles() {
    let hard = test_matrices::EcoParams {
        core_frac: 0.8,
        hub_frac: 0.02,
        mean_offdiag: 20.0,
        p_backward: 0.2,
    };
    let matrices: Vec<(&str, Csc)> = vec![
        ("eco_800", test_matrices::eco(800, 11, &test_matrices::EcoParams::default())),
        ("eco_3000", test_matrices::eco(3000, 12, &test_matrices::EcoParams::default())),
        ("eco_8000", test_matrices::eco(8000, 13, &test_matrices::EcoParams::default())),
        ("ecohard_3000", test_matrices::eco(3000, 14, &hard)),
        ("dense_300", test_matrices::dense(300, 0.05, 15)),
        ("dense_2000", test_matrices::dense(2000, 0.004, 16)),
    ];
    let (mut ndense, mut compactions) = (0, 0);
    for (name, a) in &matrices {
        for (dense, aggressive) in CONTROLS {
            let info = same_order(name, a.n(), a.colptr(), a.rowidx(), dense, aggressive);
            assert!(!info.jumbled, "{name}: the generators write sorted columns");
            ndense += info.ndense;
            compactions += info.compactions;
        }
    }
    // the comparison says nothing about a path that no matrix here takes
    assert!(ndense > 0, "no matrix had a dense row");
    assert!(compactions > 0, "no matrix made AMD compact its workspace");
}

#[test]
fn same_order_as_suitesparse_on_small_patterns() {
    let mut rng = StdRng::seed_from_u64(21);
    let (mut ndense, mut compactions) = (0, 0);
    // every size from the empty matrix up, then a few hundred rows with hubs
    for case in 0..1500 {
        let n = if case < 1200 { case % 60 } else { rng.random_range(60..400) };
        let mean = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 30.0][case % 7];
        let hubs = [0, 0, 1, 3][case % 4].min(n);
        let (colptr, rowidx) = random_pattern(&mut rng, n, mean, hubs, case % 3 != 0);
        for (dense, aggressive) in CONTROLS {
            let info = same_order(&format!("case {case}"), n, &colptr, &rowidx, dense, aggressive);
            ndense += info.ndense;
            compactions += info.compactions;
        }
    }
    assert!(ndense > 0, "no pattern had a dense row");
    assert!(compactions > 0, "no pattern made AMD compact its workspace");
}

/// AMD accepts columns that are not sorted or hold a row twice: it then orders the
/// transpose, cleaned. The solver never gives it such columns; the port keeps the behavior.
#[test]
fn same_order_as_suitesparse_when_columns_are_unsorted_or_repeat_entries() {
    let mut rng = StdRng::seed_from_u64(22);
    let mut jumbled = 0;
    for case in 0..400 {
        let n = if case < 300 { case % 50 } else { rng.random_range(50..300) };
        let (cp, ri) =
            random_pattern(&mut rng, n, [1.0, 3.0, 9.0][case % 3], case % 2, case % 4 != 0);
        let mut colptr = vec![0];
        let mut rowidx = Vec::new();
        for j in 0..n {
            let mut col = ri[cp[j]..cp[j + 1]].to_vec();
            for k in 0..col.len() {
                if rng.random_bool(0.3) {
                    col.push(col[k]);
                }
            }
            col.shuffle(&mut rng);
            rowidx.extend(col);
            colptr.push(rowidx.len());
        }
        for (dense, aggressive) in CONTROLS {
            jumbled += usize::from(
                same_order(&format!("case {case}"), n, &colptr, &rowidx, dense, aggressive).jumbled,
            );
        }
    }
    assert!(jumbled > 1000, "only {jumbled} of 1600 runs had a jumbled pattern");
}

/// The matrices of `common::probe_matrices` (ignored by default). Prints the time of both
/// orderings, the best of `FASTLCA_PROBE_REPETITIONS` runs (5).
#[test]
#[ignore]
fn probe_same_order_as_suitesparse_on_real_matrices() {
    let reps: usize =
        std::env::var("FASTLCA_PROBE_REPETITIONS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    for (name, a) in &common::probe_matrices() {
        for (dense, aggressive) in CONTROLS {
            let info = same_order(name, a.n(), a.colptr(), a.rowidx(), dense, aggressive);
            let best = |f: &dyn Fn()| {
                (0..reps)
                    .map(|_| {
                        let t = std::time::Instant::now();
                        f();
                        t.elapsed().as_secs_f64()
                    })
                    .fold(f64::INFINITY, f64::min)
            };
            let t_c =
                best(&|| drop(suitesparse_amd(a.n(), a.colptr(), a.rowidx(), dense, aggressive)));
            let t_rust =
                best(&|| drop(amd::order(a.n(), a.colptr(), a.rowidx(), dense, aggressive)));
            eprintln!(
                "{name:22} n={:6} nnz={:8} dense={dense:4} aggressive={aggressive:5} same order; ndense={:5} compactions={:2} SuiteSparse {:8.3} ms, Rust {:8.3} ms",
                a.n(),
                a.nnz(),
                info.ndense,
                info.compactions,
                t_c * 1e3,
                t_rust * 1e3
            );
        }
    }
}
