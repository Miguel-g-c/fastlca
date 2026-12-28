//! `Options::check_finite`: with it off the scans for NaN and infinity are skipped and
//! nothing else changes. Finite input gives the same bits; NaN and infinity give no
//! panic; the options with it off are other options wherever those with the check off
//! are.

mod common;

use common::rows_swapped;
use fastlca_solver::{Cache, Csc, Error, Factorization, Options, Precision, SolvedBy, Symbolic};
use fastlca_test_matrices as test_matrices;

const PRECISIONS: [Precision; 3] = [Precision::F64, Precision::Mixed, Precision::F32];

const BAD: [f64; 3] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];

/// A sparse LCA-like matrix, a dense table (more than 64 entries per column, so its
/// batches are sampled), and the sparse one with rows 0 and 1 swapped (GMRES cannot take
/// it, so the one-shot solve factorizes it the first time).
fn matrices() -> [(&'static str, Csc); 3] {
    let eco = test_matrices::eco(2000, 11, &test_matrices::EcoParams::default());
    let swapped = rows_swapped(&eco);
    [("eco", eco), ("dense", test_matrices::dense(300, 0.3, 12)), ("swapped", swapped)]
}

/// The same pattern with every third value moved by 1%.
fn moved(a: &Csc) -> Csc {
    let mut m = a.clone();
    for (p, v) in m.values_mut().iter_mut().enumerate() {
        if p % 3 == 0 {
            *v *= 1.01;
        }
    }
    m
}

fn same_bits(x: &[f64], y: &[f64]) -> bool {
    x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits())
}

/// k right-hand sides with a few non-zeros each.
fn rhs(n: usize, k: usize) -> Vec<f64> {
    let mut b = vec![0f64; n * k];
    for c in 0..k {
        for q in 0..5 {
            b[c * n + (c * 389 + q * 1009 + 17) % n] = 1.0 + q as f64;
        }
    }
    b
}

/// One solve, a transposed one and a block of 32 by `lu`, with their results.
fn solves(lu: &Factorization) -> Vec<(Result<(), Error>, Vec<f64>)> {
    let n = lu.n();
    let mut out = Vec::new();
    for (k, transpose) in [(1, false), (1, true), (32, false)] {
        let mut x = rhs(n, k);
        let r = if transpose { lu.solve_transposed(&mut x) } else { lu.solve(&mut x) };
        out.push((r, x));
    }
    out
}

fn agree(on: &[(Result<(), Error>, Vec<f64>)], off: &[(Result<(), Error>, Vec<f64>)], label: &str) {
    for (k, ((r_on, x_on), (r_off, x_off))) in on.iter().zip(off).enumerate() {
        assert!(r_on.is_ok() && r_off.is_ok(), "{label} solve {k}: {r_on:?} {r_off:?}");
        assert!(same_bits(x_on, x_off), "{label} solve {k}: other bits");
    }
}

/// On finite input the switch changes no bit: a factorization, a refactorization (with
/// the matrix and with the values alone), one solve, a transposed one, a block, and the
/// one-shot solve by each of its ways.
#[test]
fn off_on_finite_input_gives_the_same_bits() {
    let mut ways = Vec::new();
    for (name, a) in matrices() {
        let m = moved(&a);
        for precision in PRECISIONS {
            let label = format!("{name} {precision:?}");
            let on = Options::new(precision);
            let off = on.check_finite(false);
            let lu_on = Symbolic::new(&a, &on).unwrap().factor(&a).unwrap();
            let mut lu_off = Symbolic::new(&a, &off).unwrap().factor(&a).unwrap();
            agree(&solves(&lu_on), &solves(&lu_off), &format!("{label} factor"));
            let mut lu_on = lu_on;
            lu_on.refactor(&m).unwrap();
            lu_off.refactor(&m).unwrap();
            agree(&solves(&lu_on), &solves(&lu_off), &format!("{label} refactor"));
            lu_on.refactor_values(a.values()).unwrap();
            lu_off.refactor_values(a.values()).unwrap();
            agree(&solves(&lu_on), &solves(&lu_off), &format!("{label} refactor_values"));
        }
        // the one-shot solve: GMRES, the factors and the kept factors (the swapped matrix,
        // which GMRES cannot take, is factorized the first time)
        for precision in [Precision::F64, Precision::Mixed] {
            let label = format!("{name} {precision:?} solve_once");
            let on = Options::new(precision);
            let (cache_on, cache_off) = (Cache::new(), Cache::new());
            let b = rhs(a.n(), 1);
            for (k, matrix) in [&a, &a, &a, &m, &m].into_iter().enumerate() {
                let (mut x_on, mut x_off) = (b.clone(), b.clone());
                let via_on = cache_on.solve_once(matrix, &mut x_on, &on, false).unwrap();
                let via_off = cache_off
                    .solve_once(matrix, &mut x_off, &on.check_finite(false), false)
                    .unwrap();
                assert_eq!(via_on, via_off, "{label} call {k}");
                assert!(same_bits(&x_on, &x_off), "{label} call {k} ({via_on:?}): other bits");
                ways.push(via_on);
            }
        }
    }
    for way in [SolvedBy::Gmres, SolvedBy::NewFactorization, SolvedBy::KeptFactors] {
        assert!(ways.contains(&way), "no one-shot solve went by {way:?}: {ways:?}");
    }
}

/// With the switch off a NaN or an infinity in the matrix or in the right-hand side is no
/// panic (also in a debug build): any result will do. With it on the errors are those of
/// the scans.
#[test]
fn off_on_nan_and_infinity_does_not_panic() {
    let a = test_matrices::eco(400, 21, &test_matrices::EcoParams::default());
    let n = a.n();
    let diag =
        (a.colptr()[n / 2]..a.colptr()[n / 2 + 1]).find(|&p| a.rowidx()[p] == n / 2).unwrap();
    let off_diag = (0..a.nnz()).find(|&p| p != diag && p > a.nnz() / 2).unwrap();
    for precision in PRECISIONS {
        let on = Options::new(precision);
        let off = on.check_finite(false);
        let sym = Symbolic::new(&a, &off).unwrap();
        for bad in BAD {
            let label = format!("{precision:?} {bad}");
            // in the matrix: on the diagonal and off it
            for at in [diag, off_diag, 0] {
                let mut m = a.clone();
                m.values_mut()[at] = bad;
                if let Ok(lu) = sym.factor(&m) {
                    let _ = solves(&lu);
                }
                let mut lu = sym.factor(&a).unwrap();
                let _ = lu.refactor(&m);
                let _ = solves(&lu);
                let _ = lu.refactor_values(m.values());
                let _ = solves(&lu);
                let mut x = rhs(n, 1);
                let _ = lu.solve_without_check(&mut x);
                // the one-shot solve: a new matrix, then one whose factors are kept
                let cache = Cache::new();
                for _ in 0..3 {
                    let _ = cache.solve_once(&m, &mut rhs(n, 1), &off, false);
                }
                for _ in 0..2 {
                    let _ = cache.solve_once(&a, &mut rhs(n, 1), &off, false);
                }
                let _ = cache.solve_once(&m, &mut rhs(n, 1), &off, false);
                // with the switch on
                let sym_on = sym.with_options(on).unwrap();
                assert!(
                    matches!(sym_on.factor(&m), Err(Error::NonFiniteMatrix)),
                    "{label} at {at}: factor"
                );
                let mut lu_on = sym_on.factor(&a).unwrap();
                assert!(
                    matches!(lu_on.refactor(&m), Err(Error::NonFiniteMatrix)),
                    "{label} at {at}: refactor"
                );
                assert!(
                    matches!(
                        Cache::new().solve_once(&m, &mut rhs(n, 1), &on, false),
                        Err(Error::NonFiniteMatrix)
                    ),
                    "{label} at {at}: solve_once"
                );
            }
            // what the switch turns off, and only that: with the check off too, a bad
            // value off the diagonal factorizes, one on the diagonal still fails the test
            // of the pivots, and a bad right-hand side solves
            let unchecked = sym.with_options(off.check(false)).unwrap();
            let mut m = a.clone();
            m.values_mut()[off_diag] = bad;
            assert!(unchecked.factor(&m).is_ok(), "{label}: off the diagonal, without the scan");
            m = a.clone();
            m.values_mut()[diag] = bad;
            let out = unchecked.factor(&m);
            assert!(
                matches!(out, Err(Error::NonFiniteMatrix)),
                "{label}: on the diagonal, without the scan: {:?}",
                out.err()
            );
            let mut b = rhs(n, 3);
            b[n + n / 3] = bad;
            let out = unchecked.factor(&a).unwrap().solve(&mut b);
            assert!(out.is_ok(), "{label}: a bad right-hand side without the scan: {out:?}");
            let mut one = rhs(n, 1);
            one[n / 3] = bad;
            let out = Cache::new().solve_once(&a, &mut one, &off, false);
            assert!(
                !matches!(out, Err(Error::NonFiniteRhs { .. })),
                "{label}: solve_once without the scan: {out:?}"
            );
            // in the right-hand side: in the second of three columns
            let lu = sym.factor(&a).unwrap();
            let mut b = rhs(n, 3);
            b[n + n / 3] = bad;
            for transpose in [false, true] {
                let _ = if transpose {
                    lu.solve_transposed(&mut b.clone())
                } else {
                    lu.solve(&mut b.clone())
                };
                let _ = if transpose {
                    lu.solve_transposed_with_full_check(&mut b.clone())
                } else {
                    lu.solve_with_full_check(&mut b.clone())
                };
                let _ = if transpose {
                    lu.solve_transposed_without_check(&mut b.clone())
                } else {
                    lu.solve_without_check(&mut b.clone())
                };
            }
            let mut one = rhs(n, 1);
            one[n / 3] = bad;
            let cache = Cache::new();
            for _ in 0..4 {
                let _ = cache.solve_once(&a, &mut one.clone(), &off, false);
                let _ = cache.solve_once(&a, &mut one.clone(), &off, true);
            }
            let _ = cache.solve_once(&moved(&a), &mut one.clone(), &off, false);
            // with the switch on
            let lu_on = sym.with_options(on).unwrap().factor(&a).unwrap();
            assert!(
                matches!(lu_on.solve(&mut b.clone()), Err(Error::NonFiniteRhs { column: 1, .. })),
                "{label}: solve"
            );
            assert!(
                matches!(
                    cache.solve_once(&a, &mut one.clone(), &on, false),
                    Err(Error::NonFiniteRhs { column: 0, .. })
                ),
                "{label}: solve_once"
            );
        }
    }
}

/// `check_finite` makes other options wherever `check` does: for `==`, and for the
/// factors a cache keeps. Neither shapes the analysis.
#[test]
fn the_switch_makes_other_options_as_the_check_does() {
    let a = test_matrices::eco(1000, 31, &test_matrices::EcoParams::default());
    let base = Options::new(Precision::F64);
    type Flip = fn(Options) -> Options;
    let flips: [(&str, Flip); 2] =
        [("check", |o| o.check(false)), ("check_finite", |o| o.check_finite(false))];
    for (name, flip) in flips {
        assert!(base != flip(base) && flip(base) == flip(base), "{name}: ==");
        // the analysis is shared
        let sym = Symbolic::new(&a, &base).unwrap();
        assert!(
            sym.with_options(flip(base)).is_some_and(|s| s.ptr_eq(&sym)),
            "{name}: with_options"
        );
        let cache = Cache::new();
        let (first, _) = cache.analyze(&a, &base).unwrap();
        let (other, hit) = cache.analyze(&a, &flip(base)).unwrap();
        assert!(hit && other.ptr_eq(&first), "{name}: Cache::analyze");
        // the kept factors are not
        let once = |opts: &Options| cache.solve_once(&a, &mut rhs(a.n(), 1), opts, false).unwrap();
        assert_eq!(
            [once(&base), once(&base), once(&base)],
            [SolvedBy::Gmres, SolvedBy::NewFactorization, SolvedBy::KeptFactors],
            "{name}"
        );
        assert_eq!(
            once(&flip(base)),
            SolvedBy::NewFactorization,
            "{name}: the factors kept with other options"
        );
        assert_eq!(once(&flip(base)), SolvedBy::KeptFactors, "{name}");
        assert_eq!(once(&base), SolvedBy::NewFactorization, "{name}: and back");
    }
}
