//! The feature `profile`: `profile::report` says where an analysis, a factorization and
//! two solves spent their time, and starts again. Without the feature this file is empty
//! (and the crate has no counter to read):
//!
//! ```text
//! cargo test --release -p fastlca-solver --features profile --test profile
//! ```
#![cfg(feature = "profile")]

use fastlca_solver::{Csc, Options, Precision, Symbolic, Tuning, profile};
use std::sync::{Mutex, MutexGuard};

/// The report is one for the process: one test at a time reads it.
fn report_to_myself() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    ONE.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[test]
fn the_report_has_the_laps_and_the_stages_and_starts_again() {
    let _mine = report_to_myself();
    let a = fastlca_test_matrices::eco(3000, 5, &fastlca_test_matrices::EcoParams::default());
    let _earlier = profile::report();
    let lu =
        Symbolic::new(&a, &Options::new(Precision::F64)).and_then(|sym| sym.factor(&a)).unwrap();
    let after_factor = profile::report();
    for line in [
        "analyze (ms): scc=",
        "mf::analyze supernodes: at ",
        "factor: assemble: ",
        "factor: eliminate: ",
    ] {
        assert!(after_factor.contains(line), "no {line:?} in:\n{after_factor}");
    }
    assert!(!after_factor.contains("solve ("), "no solve yet:\n{after_factor}");
    let mut one = vec![1.0; a.n()];
    lu.solve(&mut one).unwrap();
    let mut batch = vec![1.0; 8 * a.n()];
    lu.solve(&mut batch).unwrap();
    let after_solves = profile::report();
    for line in ["solve (1 to 4 columns): other fronts: ", "solve (batch): total: "] {
        assert!(after_solves.contains(line), "no {line:?} in:\n{after_solves}");
    }
    assert!(
        !after_solves.contains("factor: "),
        "the factorization was reported before:\n{after_solves}"
    );
    assert_eq!(profile::report(), "", "nothing ran since the last report");
}

/// The report of one factorization of `a` with `tuning`.
fn factor_report(a: &Csc, tuning: Tuning) -> String {
    let _earlier = profile::report();
    Symbolic::new(a, &Options::new(Precision::F64).tuning(tuning))
        .and_then(|sym| sym.factor(a))
        .unwrap();
    profile::report()
}

/// A dense block whose 2×2 principal minors are all zero: a_ii = 1, and a_ij·a_ji = 1
/// with powers of two. Whichever pivot is eliminated first leaves exactly 0 on the
/// diagonal below it, on every kernel, so elimination on the diagonal refuses the next
/// pivot. Nonsingular.
fn zero_second_pivot(n: usize) -> Csc {
    let mut t = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let h = i.min(j) * 31 + i.max(j) * 17;
            let (sign, e) = (if h % 3 == 0 { -1.0 } else { 1.0 }, (h % 5) as i32 - 2);
            t.push((i, j, if i == j { 1.0 } else { sign * 2f64.powi(if i < j { e } else { -e }) }));
        }
    }
    Csc::from_triplets(n, t)
}

/// Two settings, seen in the report by the elimination they choose, whatever the BLAS
/// computes. `try_without_pivoting`: the table's front of 900 pivots is tried without pivoting
/// (the line of its precheck), or factorized by the blocked LU with partial pivoting
/// (its counters). `small_front_flops`: a front of 100 pivots whose second pivot is zero is
/// eliminated by hand, which pivots there, or with the limit at 0 by the blocked LU
/// without pivoting, which refuses the pivot and says so.
#[test]
fn the_report_shows_the_elimination_a_setting_chooses() {
    let _mine = report_to_myself();
    let tuned = |change: fn(&mut Tuning)| {
        let mut t = Tuning::default();
        change(&mut t);
        t
    };
    let table = fastlca_test_matrices::dense(900, 0.134, 11);
    let free = factor_report(&table, Tuning::default());
    assert!(
        free.contains("precheck") && !free.contains("big front LU"),
        "try_without_pivoting:\n{free}"
    );
    let pivoting = factor_report(&table, tuned(|t| t.try_without_pivoting = false));
    assert!(
        pivoting.contains("big front LU: base getrf: ") && !pivoting.contains("precheck"),
        "try_without_pivoting off:\n{pivoting}"
    );

    let a = zero_second_pivot(100);
    let by_hand = factor_report(&a, Tuning::default());
    assert!(!by_hand.contains("nopiv refused"), "small_front_flops:\n{by_hand}");
    let blocked = factor_report(&a, tuned(|t| t.small_front_flops = 0));
    assert!(blocked.contains("nopiv refused at col "), "small_front_flops 0:\n{blocked}");
}
