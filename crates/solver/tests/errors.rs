//! One test per variant of `Error`: when it is returned, with the three precisions where
//! it applies, and what the right-hand side holds afterwards.

use fastlca_solver::{Cache, Csc, Error, Factorization, Options, Precision, Symbolic};

const PRECISIONS: [Precision; 3] = [Precision::F64, Precision::Mixed, Precision::F32];

/// A = [ 1.0 -0.5  0.0 ]
///     [-0.2  1.0 -0.1 ]
///     [ 0.0 -0.3  1.0 ]
fn small() -> Csc {
    Csc::new(
        3,
        vec![0, 2, 5, 7],
        vec![0, 1, 0, 1, 2, 1, 2],
        vec![1.0, -0.2, -0.5, 1.0, -0.3, -0.1, 1.0],
    )
    .unwrap()
}

/// A⁻¹ e1 for `small()`.
const SMALL_X: [f64; 3] = [97.0 / 87.0, 20.0 / 87.0, 6.0 / 87.0];

fn factor(a: &Csc, precision: Precision) -> Factorization {
    Symbolic::new(a, &Options::new(precision)).unwrap().factor(a).unwrap()
}

type Solve<'a> = Box<dyn Fn(&mut [f64]) -> Result<(), Error> + 'a>;

/// The six solves of a factorization.
fn solves(lu: &Factorization) -> [(&'static str, Solve<'_>); 6] {
    [
        ("solve", Box::new(|b| lu.solve(b))),
        ("solve_transposed", Box::new(|b| lu.solve_transposed(b))),
        ("solve_with_full_check", Box::new(|b| lu.solve_with_full_check(b))),
        ("solve_transposed_with_full_check", Box::new(|b| lu.solve_transposed_with_full_check(b))),
        ("solve_without_check", Box::new(|b| lu.solve_without_check(b))),
        ("solve_transposed_without_check", Box::new(|b| lu.solve_transposed_without_check(b))),
    ]
}

/// The factorization answers e1 for `small()`.
fn works(lu: &Factorization, label: &str) {
    let mut x = vec![1.0, 0.0, 0.0];
    lu.solve(&mut x).unwrap_or_else(|why| panic!("{label}: {why}"));
    assert!(x.iter().zip(SMALL_X).all(|(v, r)| (v - r).abs() < 1e-5), "{label}: {x:?}");
}

/// After a refactor that failed with `expected`, every solve returns that error and NaN,
/// until a refactor succeeds.
fn unusable_until_refactored(
    lu: &mut Factorization,
    expected: &dyn Fn(&Error) -> bool,
    label: &str,
) {
    for (call, f) in solves(lu) {
        let mut x = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let out = f(&mut x);
        assert!(out.as_ref().is_err_and(expected), "{label} {call}: {out:?}");
        assert!(x.iter().all(|v| v.is_nan()), "{label} {call}: {x:?}");
    }
    assert!(!lu.is_factor_of(&small()), "{label}");
    lu.refactor(&small()).unwrap();
    works(lu, label);
}

/// A malformed matrix is refused where it would be made: there is no `Csc` to analyze.
#[test]
fn malformed() {
    let mut rowidx = small().rowidx().to_vec();
    rowidx[1] = 3;
    let out = Csc::new(3, small().colptr().to_vec(), rowidx, small().values().to_vec());
    assert!(matches!(&out, Err(Error::Malformed(why)) if why.contains("row 3")), "{out:?}");
    let text = out.unwrap_err().to_string();
    assert!(text.starts_with("malformed matrix") && text.contains("row 3"), "{text}");
}

#[test]
fn pattern_mismatch() {
    // the same counts, another row in column 0
    let other = Csc::new(
        3,
        small().colptr().to_vec(),
        vec![0, 2, 0, 1, 2, 1, 2],
        small().values().to_vec(),
    )
    .unwrap();
    for precision in PRECISIONS {
        let sym = Symbolic::new(&small(), &Options::new(precision)).unwrap();
        assert!(matches!(sym.factor(&other), Err(Error::PatternMismatch)), "{precision:?}: factor");
        let mut lu = sym.factor(&small()).unwrap();
        assert!(
            matches!(lu.refactor(&other), Err(Error::PatternMismatch)),
            "{precision:?}: refactor"
        );
        unusable_until_refactored(
            &mut lu,
            &|e| matches!(e, Error::PatternMismatch),
            &format!("{precision:?} refactor"),
        );
        // the values alone: one too few, one too many
        for vals in [&small().values()[..6], &[small().values(), &[1.0]].concat()[..]] {
            assert!(
                matches!(lu.refactor_values(vals), Err(Error::PatternMismatch)),
                "{precision:?}: {} values",
                vals.len()
            );
            unusable_until_refactored(
                &mut lu,
                &|e| matches!(e, Error::PatternMismatch),
                &format!("{precision:?} refactor_values"),
            );
        }
    }
}

#[test]
fn singular() {
    // a zero on the diagonal of a product outside any cycle; two products that are each
    // other's only input in equal amounts
    let zero_diag =
        |d: f64| Csc::from_triplets(3, vec![(0, 0, 1.0), (1, 1, d), (2, 2, 1.0), (0, 1, -0.5)]);
    let cycle = |d: f64| {
        Csc::from_triplets(3, vec![(0, 0, 1.0), (1, 0, -1.0), (0, 1, -1.0), (1, 1, d), (2, 2, 1.0)])
    };
    for precision in PRECISIONS {
        for (label, singular, sound) in
            [("zero diagonal", zero_diag(0.0), zero_diag(1.0)), ("cycle", cycle(1.0), cycle(2.0))]
        {
            let label = format!("{precision:?} {label}");
            let sym = Symbolic::new(&sound, &Options::new(precision)).unwrap();
            let out = sym.factor(&singular);
            assert!(
                matches!(&out, Err(Error::Singular(why)) if why.starts_with("singular matrix")),
                "{label}: factor: {:?}",
                out.err()
            );
            let mut lu = sym.factor(&sound).unwrap();
            for values_only in [false, true] {
                let out = if values_only {
                    lu.refactor_values(singular.values())
                } else {
                    lu.refactor(&singular)
                };
                assert!(matches!(out, Err(Error::Singular(_))), "{label}: refactor: {out:?}");
                let mut x = vec![1.0, 1.0, 1.0];
                assert!(
                    matches!(lu.solve(&mut x), Err(Error::Singular(_))),
                    "{label}: solve after the refactor"
                );
                assert!(x.iter().all(|v| v.is_nan()), "{label}: {x:?}");
                lu.refactor(&sound).unwrap();
                let mut x = vec![0.0, 0.0, 1.0];
                lu.solve(&mut x).unwrap();
                assert_eq!(x, [0.0, 0.0, 1.0], "{label}: after a refactor that succeeded");
            }
        }
    }
}

#[test]
fn non_finite_matrix() {
    for precision in PRECISIONS {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            // on the diagonal, and off it
            for at in [0, 1, 6] {
                let label = format!("{precision:?} {bad} at {at}");
                let mut a = small();
                a.values_mut()[at] = bad;
                let sym = Symbolic::new(&small(), &Options::new(precision)).unwrap();
                assert!(matches!(sym.factor(&a), Err(Error::NonFiniteMatrix)), "{label}: factor");
                let mut lu = sym.factor(&small()).unwrap();
                assert!(
                    matches!(lu.refactor(&a), Err(Error::NonFiniteMatrix)),
                    "{label}: refactor"
                );
                unusable_until_refactored(
                    &mut lu,
                    &|e| matches!(e, Error::NonFiniteMatrix),
                    &label,
                );
                assert!(
                    matches!(lu.refactor_values(a.values()), Err(Error::NonFiniteMatrix)),
                    "{label}: refactor_values"
                );
            }
        }
    }
    let mut a = small();
    a.values_mut()[2] = f64::NAN;
    let mut b = [1.0, 0.0, 0.0];
    assert!(matches!(
        Cache::new().solve_once(&a, &mut b, &Options::default(), false),
        Err(Error::NonFiniteMatrix)
    ));
    assert!(b.iter().all(|v| v.is_nan()));
}

#[test]
fn non_finite_rhs() {
    for precision in PRECISIONS {
        let lu = factor(&small(), precision);
        for bad in [f64::NAN, f64::INFINITY] {
            for (call, f) in solves(&lu) {
                // three columns, the bad value in the second and again in the third
                let mut b = vec![1.0, 0.0, 0.0, 0.0, 0.0, bad, bad, 0.0, 0.0];
                let out = f(&mut b);
                assert!(
                    matches!(out, Err(Error::NonFiniteRhs { column: 1, .. })),
                    "{precision:?} {call} {bad}: {out:?}"
                );
                assert!(b.iter().all(|v| v.is_nan()), "{precision:?} {call} {bad}: {b:?}");
            }
        }
        // the factorization is as it was
        works(&lu, &format!("{precision:?}"));
    }
    let mut b = [1.0, f64::NAN, 0.0];
    assert!(matches!(
        Cache::new().solve_once(&small(), &mut b, &Options::default(), true),
        Err(Error::NonFiniteRhs { column: 0, .. })
    ));
    assert!(b.iter().all(|v| v.is_nan()));
}

/// A matrix that factorizes and whose first product cannot be supplied in f64: its
/// diagonal entry is 1e-310, so one unit of it takes 1e310 runs of its process. The
/// second product is ordinary.
#[test]
fn accuracy() {
    let a = Csc::from_triplets(2, vec![(0, 0, 1e-310), (1, 1, 2.0)]);
    for precision in [Precision::F64, Precision::Mixed] {
        let lu = factor(&a, precision);
        for (call, f) in solves(&lu).into_iter().take(4) {
            // columns: one of the second product, one of the first, both, the second again
            let mut b = vec![0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 4.0];
            let out = f(&mut b);
            assert!(
                matches!(out, Err(Error::AccuracyNotReached { column: 1, backward_error, .. }) if backward_error == f64::INFINITY),
                "{precision:?} {call}: {out:?}"
            );
            assert_eq!(
                b[..2],
                [0.0, 0.5],
                "{precision:?} {call}: a column that did not fail holds its solution"
            );
            assert!(b[2..6].iter().all(|v| v.is_nan()), "{precision:?} {call}: {b:?}");
            assert_eq!(b[6..], [0.0, 2.0], "{precision:?} {call}");
            let text = out.unwrap_err().to_string();
            assert!(text.contains("ill-conditioned") && text.contains("column 1"), "{text}");
        }
        // one failure does not stay with the factorization
        let mut b = vec![0.0, 1.0];
        lu.solve(&mut b).unwrap();
        assert_eq!(b, [0.0, 0.5]);
    }
    // the factors alone are not checked: what they give is returned, here an infinity
    for lu in [
        factor(&a, Precision::F32),
        Symbolic::new(&a, &Options::default().check(false)).unwrap().factor(&a).unwrap(),
    ] {
        let mut b = vec![1.0, 1.0];
        lu.solve(&mut b).unwrap();
        assert_eq!(b, [f64::INFINITY, 0.5]);
    }
    let mut b = vec![1.0, 1.0];
    assert!(
        matches!(factor(&a, Precision::F64).solve_without_check(&mut b), Ok(()))
            && b[0] == f64::INFINITY
    );
}

#[test]
fn dimension() {
    for precision in PRECISIONS {
        let lu = factor(&small(), precision);
        for (call, f) in solves(&lu) {
            for len in [1usize, 2, 4, 8] {
                let mut b = vec![7.0; len];
                let out = f(&mut b);
                assert!(
                    matches!(out, Err(Error::DimensionMismatch { expected: 3, got, .. }) if got == len),
                    "{precision:?} {call}, {len} values: {out:?}"
                );
                assert!(
                    b.iter().all(|&v| v == 7.0),
                    "{precision:?} {call}: the right-hand side was written to"
                );
            }
            // no column, one column, two columns
            assert!(f(&mut []).is_ok(), "{precision:?} {call}: no column");
            assert!(
                f(&mut [1.0, 0.0, 0.0]).is_ok() && f(&mut [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).is_ok(),
                "{precision:?} {call}"
            );
        }
        // a matrix of no rows: the only right-hand side is the empty one
        let empty = Csc::new(0, vec![0], vec![], vec![]).unwrap();
        let lu = factor(&empty, precision);
        assert_eq!((lu.n(), lu.factor_nnz()), (0, 0));
        for (call, f) in solves(&lu) {
            assert!(f(&mut []).is_ok(), "{precision:?} {call}: n = 0");
            let out = f(&mut [1.0]);
            assert!(
                matches!(out, Err(Error::DimensionMismatch { expected: 0, got: 1, .. })),
                "{precision:?} {call}: n = 0, one value: {out:?}"
            );
        }
    }
    let mut b = [1.0, 2.0];
    assert!(matches!(
        Cache::new().solve_once(&small(), &mut b, &Options::default(), false),
        Err(Error::DimensionMismatch { expected: 3, got: 2, .. })
    ));
    assert_eq!(b, [1.0, 2.0]);
}

/// An analysis, a factorization, a cache and a GMRES plan can be shared between threads
/// and sent to another one, and an error can be kept or sent: the compiler checks it here.
#[test]
fn the_types_are_send_and_sync() {
    fn send_and_sync<T: Send + Sync>() {}
    send_and_sync::<Symbolic>();
    send_and_sync::<Factorization>();
    send_and_sync::<Cache>();
    send_and_sync::<fastlca_solver::iterative::GmresPlan>();
    send_and_sync::<Error>();
    send_and_sync::<Options>();
    fn error<T: std::error::Error + Clone + 'static>() {}
    error::<Error>();
}
