//! A matrix that is not of the analyzed pattern, or a right-hand side of another size, is
//! refused and changes nothing. A factorization knows the matrix it is of.

mod common;

use common::{eco, factor, moved, opts, permuted_rows};
use fastlca_solver::{Cache, Csc, Error, Factorization, Symbolic};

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

const PRECISIONS: [&str; 3] = ["fastlca-f64", "fastlca-mixed", "fastlca-f32"];

/// A solve of e1 with `small()`: right, and no error.
fn solves_small(s: &Factorization, label: &str) {
    let mut x = vec![1.0, 0.0, 0.0];
    s.solve(&mut x).unwrap_or_else(|why| panic!("{label}: {why}"));
    assert!(x.iter().zip(SMALL_X).all(|(v, r)| (v - r).abs() < 1e-5), "{label}: {x:?}");
}

/// None of these may panic, in any state of a factorization.
fn queries(s: &Factorization) {
    let _ = (
        s.n(),
        s.factor_nnz(),
        s.column_order(),
        s.info(),
        s.symbolic().options(),
        s.is_factor_of(&small()),
    );
}

/// `factor` and `refactor` refuse a matrix that is not the analyzed pattern.
#[test]
fn factor_refuses_another_pattern() {
    let a = small();
    // another matrix: 2 × 2
    let smaller = Csc::new(2, vec![0, 2, 4], vec![0, 1, 0, 1], vec![1.0, -0.5, -0.5, 1.0]).unwrap();
    // (the same arrays with one value too many are not a matrix: `Csc::new` refuses them,
    // tests/malformed.rs. Such values alone are tried with `refactor_values` below)
    let longer = [a.values(), &[1.0]].concat();
    for name in PRECISIONS {
        let sym = Symbolic::new(&a, &opts(name)).unwrap();
        assert!(matches!(sym.factor(&smaller), Err(Error::PatternMismatch)), "{name}: factor");
        let mut s = sym.factor(&a).unwrap();
        assert!(matches!(s.refactor(&smaller), Err(Error::PatternMismatch)), "{name}: refactor");
        assert_eq!(
            Error::PatternMismatch.to_string(),
            "not the sparsity pattern that was analyzed"
        );
        // the factorization cannot be used until a refactor succeeds
        let mut x = vec![1.0, 0.0, 0.0];
        assert!(matches!(s.solve(&mut x), Err(Error::PatternMismatch)), "{name}: solve");
        assert!(x.iter().all(|v| v.is_nan()), "{name}: {x:?}");
        queries(&s);
        assert!(!s.is_factor_of(&a), "{name}: the factors of nothing");
        // the right matrix afterwards clears it
        s.refactor(&a).unwrap();
        solves_small(&s, &format!("{name}, then the analyzed pattern"));
        // the values alone: another count is refused the same way
        for (label, vals) in [("smaller", smaller.values()), ("one value more", &longer[..])] {
            assert!(
                matches!(s.refactor_values(vals), Err(Error::PatternMismatch)),
                "{name} {label}: refactor_values"
            );
            s.refactor_values(a.values()).unwrap();
            solves_small(&s, &format!("{name} {label}, then the values"));
        }
    }
}

/// Same n and number of entries, other rows. The row indices are compared in every
/// build: it is another pattern.
#[test]
fn same_counts_with_other_rows_are_another_pattern() {
    let a = small();
    // rows of column 0 are (0, 2) instead of (0, 1)
    let other = Csc::new(
        3,
        vec![0, 2, 5, 7],
        vec![0, 2, 0, 1, 2, 1, 2],
        vec![1.0, -0.2, -0.5, 1.0, -0.3, -0.1, 1.0],
    )
    .unwrap();
    for name in PRECISIONS {
        let sym = Symbolic::new(&a, &opts(name)).unwrap();
        assert!(!sym.same_pattern(&other));
        assert!(matches!(sym.factor(&other), Err(Error::PatternMismatch)), "{name}: factor");
        let mut s = sym.factor(&a).unwrap();
        assert!(matches!(s.refactor(&other), Err(Error::PatternMismatch)), "{name}: refactor");
        let mut x = vec![1.0, 0.0, 0.0];
        assert!(matches!(s.solve(&mut x), Err(Error::PatternMismatch)), "{name}: solve");
        assert!(x.iter().all(|v| v.is_nan()), "{name}: {x:?}");
        queries(&s);
    }
}

/// A right-hand side that is not a whole number of columns is an error that says the
/// sizes, and nothing is written to it.
#[test]
fn wrong_sizes_are_errors_with_the_sizes() {
    let a = small();
    for name in PRECISIONS {
        let s = factor(name, &a);
        type Solve<'a> = &'a dyn Fn(&mut [f64]) -> Result<(), Error>;
        let calls: [(&str, Solve); 6] = [
            ("solve", &|b| s.solve(b)),
            ("solve_transposed", &|b| s.solve_transposed(b)),
            ("solve_with_full_check", &|b| s.solve_with_full_check(b)),
            ("solve_transposed_with_full_check", &|b| s.solve_transposed_with_full_check(b)),
            ("solve_without_check", &|b| s.solve_without_check(b)),
            ("solve_transposed_without_check", &|b| s.solve_transposed_without_check(b)),
        ];
        for (call, f) in calls {
            for len in [1usize, 2, 4, 5, 7] {
                let mut b = vec![1.0; len];
                let out = f(&mut b);
                assert!(
                    matches!(out, Err(Error::DimensionMismatch { expected: 3, got, .. }) if got == len),
                    "{name} {call}, {len} values for 3 rows: {out:?}"
                );
                assert!(b.iter().all(|&v| v == 1.0), "{name} {call}, {len} values: written to");
                let why = out.unwrap_err().to_string();
                assert!(
                    why.contains("sizes") && why.contains(&len.to_string()) && why.contains('3'),
                    "{name} {call}: {why}"
                );
            }
            // no column at all is a whole number of columns
            assert!(f(&mut []).is_ok(), "{name} {call}: an empty right-hand side");
        }
        // and the factorization is not harmed by it
        solves_small(&s, name);
    }
    let mut b = [1.0, 0.0, 0.0, 5.0];
    let out = Cache::new().solve_once(&a, &mut b, &opts("fastlca-f64"), false);
    assert!(
        matches!(out, Err(Error::DimensionMismatch { expected: 3, got: 4, .. })),
        "solve_once, 4 values for 3 rows: {out:?}"
    );
    assert_eq!(b, [1.0, 0.0, 0.0, 5.0]);
}

/// `is_factor_of` says whether a matrix is the one that was factorized, whatever it
/// reads to know it (the values kept for the check, or the buffers of the factors with
/// the check off). True for the matrix and for a copy of it, false when any single value
/// differs, for rows in the order of the columns and in another order, after a
/// factorization and after `refactor_values`.
#[test]
fn is_factor_of_tells_one_changed_value() {
    let plain = eco(3000, 73);
    for (label, a) in
        [("plain", plain.clone()), ("rows in another order", permuted_rows(&plain, 11))]
    {
        let mut state = 5u64;
        let other = moved(&a, 0.01, &mut state);
        for name in [
            "fastlca-f64",
            "fastlca-mixed",
            "fastlca-f64-nocheck",
            "fastlca-mixed-nocheck",
            "fastlca-f32",
        ] {
            let mut s = factor(name, &a);
            for (stage, m) in [("factor", &a), ("refactor_values", &other)] {
                if stage == "refactor_values" {
                    s.refactor_values(m.values()).unwrap();
                    assert!(
                        !s.is_factor_of(&a),
                        "{label} {name}: still the first matrix after {stage}"
                    );
                }
                assert!(
                    s.is_factor_of(m) && s.is_factor_of(&m.clone()),
                    "{label} {name} {stage}: not its own matrix"
                );
                // one value: the first, the last, and one in each tenth of the array
                let nnz = m.values().len();
                for p in (0..10).map(|t| t * nnz / 10 + t).chain([nnz - 1]) {
                    let mut c = m.clone();
                    c.values_mut()[p] *= 1.0 + 1e-15;
                    assert!(c.values()[p] != m.values()[p]);
                    assert!(
                        !s.is_factor_of(&c),
                        "{label} {name} {stage}: value {p} of {nnz} differs and it says the same matrix"
                    );
                }
            }
        }
    }
}
