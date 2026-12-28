//! The comparison is fair only if every solver behind the harness interface is right:
//! each must solve A x = b and Aᵀ y = c to backward error ~ machine precision on the
//! synthetic profiles, for one and many right-hand sides and after new values. fastLCA's
//! own tests are in crates/solver/tests.

mod common;

use fastlca_benchmark::bench::backward_error;
use fastlca_benchmark::solvers::{self, LuSolver};
use fastlca_solver::{Csc, Symbolic};
use fastlca_test_matrices as test_matrices;
use rand::rngs::StdRng;
use rand::{RngExt as _, SeedableRng};

/// The backward error in the norm of the whole system. A solve that is not refined is only
/// small in this one: row by row, it can be larger (`bench::backward_error`).
fn normwise_error(a: &Csc, x: &[f64], b: &[f64], transpose: bool) -> f64 {
    let mut r = vec![0f64; a.n()];
    if transpose {
        a.matvec_transposed(x, &mut r)
    } else {
        a.matvec(x, &mut r)
    }
    let rn = r.iter().zip(b).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
    let xn = x.iter().fold(0f64, |s, v| s.max(v.abs()));
    let bn = b.iter().fold(0f64, |s, v| s.max(v.abs()));
    let an = if transpose {
        test_matrices::norm_inf(&a.transpose())
    } else {
        test_matrices::norm_inf(a)
    };
    rn / (an * xn + bn)
}

fn matrices() -> Vec<(&'static str, Csc)> {
    vec![
        ("eco_800", test_matrices::eco(800, 11, &test_matrices::EcoParams::default())),
        ("eco_3000", test_matrices::eco(3000, 12, &test_matrices::EcoParams::default())),
        ("dense_300", test_matrices::dense(300, 0.05, 13)),
    ]
}

fn check(s: &mut dyn LuSolver, a: &Csc, label: &str) {
    let n = a.n();
    let mut rng = StdRng::seed_from_u64(1);
    let k = 7;
    let b: Vec<f64> = (0..n * k).map(|_| rng.random_range(-1.0..1.0)).collect();
    for transpose in [false, true] {
        // block of k right-hand sides
        let mut x = b.clone();
        s.solve(a, &mut x, k, transpose);
        for c in 0..k {
            let e = normwise_error(a, &x[c * n..(c + 1) * n], &b[c * n..(c + 1) * n], transpose);
            assert!(e < 1e-13, "{label} transpose={transpose} rhs {c}: backward error {e:e}");
        }
        // single right-hand side: backward stable too, and (for f64 factors, which
        // take identical operations) the same answer as the block solve. Mixed
        // precision stops refining at a backward-error target, so on these badly
        // scaled matrices two solves agree only to cond(A)·1e-15.
        let mut x1 = b[..n].to_vec();
        s.solve(a, &mut x1, 1, transpose);
        let e1 = normwise_error(a, &x1, &b[..n], transpose);
        assert!(e1 < 1e-13, "{label} single rhs: backward error {e1:e}");
        if label.contains("mixed") {
            continue;
        }
        let diff = x1.iter().zip(&x[..n]).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
        let xn = x1.iter().fold(0f64, |m, v| m.max(v.abs()));
        assert!(diff <= 1e-10 * xn, "{label}: single vs block solve differ by {diff:e}");
    }
}

#[test]
fn all_solvers_accurate() {
    for (name, a) in matrices() {
        for &sv in solvers::NAMES {
            let mut s = solvers::make(sv, 1, &a);
            s.analyze(&a);
            s.factor(&a);
            check(s.as_mut(), &a, &format!("{sv} on {name}"));
        }
    }
}

/// The report looks for the fastest setting that is as accurate as fastLCA, so each refinement
/// has to happen where the name says so, and only there.
#[test]
fn a_solver_refines_its_solves_when_its_name_says_so() {
    let (_, a) = matrices().remove(0);
    let b = vec![1.0; a.n()];
    let error = |name: &str| {
        let mut s = solvers::make(name, 1, &a);
        s.analyze(&a);
        s.factor(&a);
        let mut x = b.clone();
        s.solve(&a, &mut x, 1, false);
        backward_error(&a, &x, &b, false)
    };
    let mut pairs = vec![
        ("umfpack", "umfpack-unsymmetric-irstep0"),
        ("umfpack-symmetric-irstep1", "umfpack-symmetric-irstep0"),
        ("umfpack-unsymmetric-irstep1", "umfpack-unsymmetric-irstep0"),
        ("klu-refined", "klu"),
        ("klu-unscaled-refined", "klu-unscaled"),
        ("faer-refined", "faer"),
    ];
    if solvers::NAMES.contains(&"lapack") {
        pairs.push(("lapack-refined", "lapack"));
    }
    for (with, without) in pairs {
        let (refined, plain) = (error(with), error(without));
        assert!(
            refined < 1e-15 && plain > 2.0 * refined,
            "{with} {refined:e}, {without} {plain:e}"
        );
    }
}

#[test]
fn refactor_with_new_values() {
    let a = test_matrices::eco(3000, 21, &test_matrices::EcoParams::default());
    let mut b = a.clone();
    let mut rng = StdRng::seed_from_u64(2);
    for v in b.values_mut().iter_mut() {
        *v *= rng.random_range(0.7..1.3);
    }
    for &sv in solvers::NAMES {
        let mut s = solvers::make(sv, 1, &a);
        s.analyze(&a);
        s.factor(&a);
        s.refactor(&b);
        check(s.as_mut(), &b, &format!("{sv} refactor"));
    }
}

/// fastLCA's dense front gives the answers of a dense LU: single solves and inverse
/// columns, both directions.
#[cfg(dense_lapack)]
#[test]
fn near_dense_block_matches_dense_lu() {
    let a = test_matrices::dense(1600, 0.9, 61);
    let n = a.n();
    let mut reference = solvers::make("lapack", 1, &a);
    reference.factor(&a);
    let mut rng = StdRng::seed_from_u64(3);
    let b: Vec<f64> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
    let agree = |x: &[f64], y: &[f64], label: &str| {
        let diff = x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
        let top = y.iter().fold(0f64, |m, v| m.max(v.abs()));
        assert!(diff <= 1e-9 * top, "{label}: differs from dense LU by {diff:e} of {top:e}");
    };
    for sv in ["fastlca-f64", "fastlca-mixed"] {
        let mut s = solvers::make(sv, 1, &a);
        s.analyze(&a);
        s.factor(&a);
        let options = solvers::options(sv, 1).unwrap();
        let info = Symbolic::new(&a, &options).unwrap().factor(&a).unwrap().info();
        assert!(info.contains("dense_front"), "{sv}: {info}");
        let order = s.rhs_order().unwrap();
        for transpose in [false, true] {
            let (mut x, mut y) = (b.clone(), b.clone());
            s.solve(&a, &mut x, 1, transpose);
            reference.solve(&a, &mut y, 1, transpose);
            agree(&x, &y, &format!("{sv} transpose={transpose}"));
            for chunk in [&order[..40], &order[700..764], &order[n - 33..]] {
                let k = chunk.len();
                let mut x = vec![0f64; n * k];
                for (t, &c) in chunk.iter().enumerate() {
                    x[t * n + c] = 1.0;
                }
                let mut y = x.clone();
                s.solve(&a, &mut x, k, transpose);
                reference.solve(&a, &mut y, k, transpose);
                agree(&x, &y, &format!("{sv} transpose={transpose} inverse columns"));
            }
        }
    }
}

/// Timing probe (ignored by default): single solves with unit vs dense right-hand sides.
#[test]
#[ignore]
fn probe_unit_rhs_solve_time() {
    let (_, a) = common::probe_matrices().remove(0);
    let n = a.n();
    let name = std::env::var("FASTLCA_PROBE_SOLVER").unwrap_or("fastlca-f64".into());
    let mut s = solvers::make(&name, 1, &a);
    s.analyze(&a);
    s.factor(&a);
    let mut rng = StdRng::seed_from_u64(3);
    let reps = 400;
    let t = std::time::Instant::now();
    for k in 0..reps {
        let mut x = vec![0f64; n];
        x[(k * 2654435761usize) % n] = 1.0;
        s.solve(&a, &mut x, 1, false);
    }
    let tu = t.elapsed().as_secs_f64() / reps as f64;
    let t = std::time::Instant::now();
    for _ in 0..reps {
        let mut x: Vec<f64> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
        s.solve(&a, &mut x, 1, false);
    }
    let td = t.elapsed().as_secs_f64() / reps as f64;
    eprintln!("unit rhs {:.3} ms, dense rhs {:.3} ms", tu * 1e3, td * 1e3);
    // where those solves spent their time (`cargo test -p fastlca-benchmark --features profile`)
    #[cfg(feature = "profile")]
    eprint!(
        "over the {} solves above, analysis and factorization included:\n{}",
        2 * reps,
        fastlca_solver::profile::report()
    );
    for nb in [2usize, 4, 8, 16, 32] {
        let t = std::time::Instant::now();
        let reps2 = 100;
        for k in 0..reps2 {
            let mut x = vec![0f64; n * nb];
            for c in 0..nb {
                x[c * n + ((k * nb + c) * 2654435761usize) % n] = 1.0;
            }
            s.solve(&a, &mut x, nb, false);
        }
        let tb = t.elapsed().as_secs_f64() / reps2 as f64;
        eprintln!(
            "batch of {nb} unit rhs: {:.3} ms ({:.3} ms per rhs)",
            tb * 1e3,
            tb * 1e3 / nb as f64
        );
    }
}

#[test]
#[ignore]
fn probe_jacobi_gmres() {
    use fastlca_solver::iterative::Preconditioner as P;
    use std::time::Instant;
    for (f, a) in common::probe_matrices() {
        let n = a.n();
        for transpose in [false, true] {
            for (restart, max_mv, prec) in
                [(60, 400, P::Jacobi), (60, 400, P::BtfGaussSeidel), (60, 60, P::BtfGaussSeidel)]
            {
                let mut b = vec![0f64; n];
                b[n / 2] = 1.0;
                let mut x = vec![0f64; n];
                let threads: usize = std::env::var("FASTLCA_PROBE_THREADS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1);
                let t = Instant::now();
                let mut plan =
                    fastlca_solver::iterative::GmresPlan::new(&a, transpose, prec).unwrap();
                plan.set_threads(threads);
                let tp = t.elapsed().as_secs_f64() * 1e3;
                let st = plan.solve(&a, &b, &mut x, 1e-15, restart, max_mv).unwrap();
                eprintln!(
                    "{f} T={transpose} {prec:?} max {max_mv} threads {threads}: {st:?}, plan {tp:.2} ms, total {:.2} ms",
                    t.elapsed().as_secs_f64() * 1e3
                );
            }
        }
    }
}

#[test]
#[ignore]
fn probe_matvec_time() {
    use std::time::Instant;
    for (f, a) in common::probe_matrices() {
        let x = vec![1.0f64; a.n()];
        let mut y = vec![0f64; a.n()];
        for t in [false, true] {
            let reps = 200;
            let s = Instant::now();
            for _ in 0..reps {
                if t { a.matvec_transposed(&x, &mut y) } else { a.matvec(&x, &mut y) }
            }
            eprintln!(
                "{f} transpose={t}: {:.1} µs per product",
                s.elapsed().as_secs_f64() * 1e6 / reps as f64
            );
        }
    }
}
