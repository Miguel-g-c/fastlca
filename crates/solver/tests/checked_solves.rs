//! The check of the solves: what it changes, on and off, and that its tolerance is reached.

mod common;

use common::{
    eco, factor, factor_with, first_guess, lu_solution, moved, opts, permuted_rows, rel_diff,
    scaled_rows, solve, weak_block, worst_backward_error,
};
use fastlca_solver::{Csc, Error, Factorization, Options, Symbolic};

/// With the check on (the default) a matrix the diagonal-pivot factors cannot handle is
/// still solved; with it off the same solve returns what the factors give, which is wrong
/// there and right on a healthy matrix. Singular input is reported either way.
#[test]
fn check_on_and_off() {
    // healthy matrix: both settings agree
    let a = eco(2000, 91);
    let n = a.n();
    let mut b = vec![0f64; n];
    b[n / 2] = 1.0;
    let reference = lu_solution(&a, &b, false);
    for name in ["fastlca-f64", "fastlca-f64-nocheck", "fastlca-mixed", "fastlca-mixed-nocheck"] {
        let s = factor(name, &a);
        for k in [1usize, 8] {
            let mut x = vec![0f64; n * k];
            for c in 0..k {
                x[c * n + n / 2] = 1.0;
            }
            solve(&s, &mut x, false).unwrap();
            for c in 0..k {
                assert!(rel_diff(&x[c * n..(c + 1) * n], &reference) < 1e-10, "{name} k={k}");
            }
        }
    }
    // a weak-diagonal block: right with the check, wrong without it, and no error
    let w = weak_block(300, 0);
    let xt: Vec<f64> = (0..w.n()).map(|i| 1.0 + (i % 3) as f64).collect();
    let mut rhs = vec![0f64; w.n()];
    w.matvec(&xt, &mut rhs);
    let run = |s: &Factorization| {
        let mut x = rhs.clone();
        let out = s.solve(&mut x);
        (rel_diff(&x, &xt), out)
    };
    let on = factor("fastlca-f64", &w);
    let (e_on, err_on) = run(&on);
    assert!(e_on < 1e-8 && err_on.is_ok(), "checked: {e_on:e} {err_on:?}");
    let off = factor("fastlca-f64-nocheck", &w);
    let (e_off, err_off) = run(&off);
    assert!(
        e_off > 1e-3 && err_off.is_ok(),
        "unchecked solve was expected to be wrong and silent: {e_off:e} {err_off:?}"
    );
    // the same analysis with the other setting of the check
    let checked = off.symbolic().with_options(opts("fastlca-f64")).unwrap();
    assert!(checked.ptr_eq(off.symbolic()));
    let (e, err) = run(&checked.factor(&w).unwrap());
    assert!(e < 1e-8 && err.is_ok());
    let unchecked = on.symbolic().with_options(opts("fastlca-f64-nocheck")).unwrap();
    assert!(run(&unchecked.factor(&w).unwrap()).0 > 1e-3);
    // singular input is reported with the check off too
    let singular = Csc::from_triplets(
        3,
        vec![(0, 0, 1.0), (1, 0, -1.0), (0, 1, -1.0), (1, 1, 1.0), (2, 2, 1.0)],
    );
    assert!(matches!(
        Symbolic::new(&singular, &opts("fastlca-f64-nocheck")).unwrap().factor(&singular),
        Err(Error::Singular(_))
    ));
    // ... and so is a non-finite demand
    let s = factor("fastlca-f64-nocheck", &a);
    let mut x = vec![f64::NAN; n];
    assert!(matches!(s.solve(&mut x), Err(Error::NonFiniteRhs { column: 0, .. })));
}

/// The tolerance of the check: the default accepts what the factors give when it passes
/// 1e-10; a tight tolerance refines every solve, single or in a batch, to rounding level.
#[test]
fn check_tolerance_is_configurable() {
    // rows in very different units, so that the unrefined solve is measurably above rounding level
    let (a, _) = scaled_rows(&eco(3000, 92), 11, 1e9);
    let n = a.n();
    for name in ["fastlca-f64", "fastlca-mixed"] {
        for k in [1usize, 12] {
            let mut b = vec![0f64; n * k];
            for c in 0..k {
                for q in 0..40 {
                    b[c * n + (c * 131 + q * 61) % n] = 1.0 + q as f64;
                }
            }
            let run = |tol: Option<f64>| {
                let s = factor_with(&tol.map_or(opts(name), |t| opts(name).check_tolerance(t)), &a);
                let mut x = b.clone();
                solve(&s, &mut x, false).unwrap();
                let worst = worst_backward_error(&a, &x, &b, k, false);
                (worst, x)
            };
            let (e_default, x_default) = run(None);
            let (e_tight, x_tight) = run(Some(Options::TIGHT_TOLERANCE));
            assert!(e_default <= 1e-10, "{name} k={k}: default {e_default:e}");
            assert!(e_tight <= 4e-15, "{name} k={k}: tight {e_tight:e}");
            assert!(
                e_tight <= e_default,
                "{name} k={k}: tight {e_tight:e} above default {e_default:e}"
            );
            for c in 0..k {
                assert!(
                    rel_diff(&x_tight[c * n..(c + 1) * n], &x_default[c * n..(c + 1) * n]) < 1e-8
                );
            }
            // a loose tolerance is a valid setting too, and a meaningless one falls back to the default
            assert!(run(Some(1e-6)).0 <= 1e-6);
            assert!(run(Some(f64::NAN)).0 <= 1e-10);
        }
    }
}

/// A batch of draws preconditioned by a checking solver converges as it does with the
/// check off, in as many block applications.
#[test]
fn stale_batch_converges_with_the_default_solvers() {
    let a = eco(4000, 7);
    let n = a.n();
    let mut b = vec![0f64; n];
    b[n - 1] = 1.0;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mats: Vec<Csc> = (0..16).map(|_| moved(&a, 0.1, &mut state)).collect();
    for name in ["fastlca-f64", "fastlca-mixed"] {
        let mut applications = Vec::new();
        for solver in [name.to_string(), format!("{name}-nocheck")] {
            let s = factor(&solver, &a);
            let mut xs = vec![first_guess(&s, &b); mats.len()];
            let (apps, done) = s.solve_perturbed_batch(&mats, &b, &mut xs, 1e-14, 200).unwrap();
            for (d, (m, x)) in mats.iter().zip(&xs).enumerate() {
                let e = m.componentwise_backward_error(x, &b, &mut vec![0f64; n], false);
                assert!(
                    done[d] && e < 1e-13,
                    "{solver}: draw {d} converged {} with backward error {e:e}",
                    done[d]
                );
            }
            applications.push(apps);
        }
        assert_eq!(
            applications[0], applications[1],
            "{name}: block applications with the check on and off"
        );
    }
}

/// A tight tolerance refines every solve to rounding level, as measured on the matrix
/// the caller holds: rows in another order than the columns (the factorization keeps the
/// values of the aligned matrix for its residuals), forward and transposed, one
/// right-hand side and a batch.
#[test]
fn a_tight_tolerance_refines_in_any_row_order() {
    let a = permuted_rows(&scaled_rows(&eco(3000, 92), 11, 1e9).0, 11);
    let n = a.n();
    for name in ["fastlca-f64", "fastlca-mixed"] {
        let s = factor_with(&opts(name).check_tolerance(Options::TIGHT_TOLERANCE), &a);
        for transpose in [false, true] {
            for k in [1usize, 12] {
                let mut b = vec![0f64; n * k];
                for c in 0..k {
                    for q in 0..40 {
                        b[c * n + (c * 131 + q * 61) % n] = 1.0 + q as f64;
                    }
                }
                let mut x = b.clone();
                solve(&s, &mut x, transpose)
                    .unwrap_or_else(|why| panic!("{name} transpose={transpose} k={k}: {why}"));
                let worst = worst_backward_error(&a, &x, &b, k, transpose);
                assert!(worst <= 4e-15, "{name} transpose={transpose} k={k}: {worst:e}");
            }
        }
    }
}
