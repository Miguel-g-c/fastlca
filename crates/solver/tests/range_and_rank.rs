//! At the limits of the numbers, an answer is right or an error, never a wrong one returned as
//! solved: demands at both ends of the range of f64, answers beyond the range of f32 or of
//! f64, and matrices whose rank only f64 factors can tell.

mod common;

use common::opts;
use fastlca_solver::{Cache, Csc, Error, SolvedBy, Symbolic};

/// Solves for k equal columns `b`, and returns the outcome with the largest componentwise
/// backward error of a column (infinite where x is not finite).
fn solve_and_measure(
    a: &Csc,
    b: &[f64],
    k: usize,
    transpose: bool,
    solver: &str,
    check: bool,
) -> Result<f64, Error> {
    let sym = Symbolic::new(a, &opts(solver).check(check))?;
    let factors = sym.factor(a)?;
    let mut x = b.repeat(k);
    if transpose { factors.solve_transposed(&mut x) } else { factors.solve(&mut x) }?;
    let mut r = vec![0f64; b.len()];
    let errors =
        x.chunks_exact(b.len()).map(|x| a.componentwise_backward_error(x, b, &mut r, transpose));
    Ok(errors.fold(0.0, f64::max))
}

/// A loop of n products. Product 5 is counted in a unit of `row_unit`, and process 6, which
/// makes what process 5 uses, in a unit of `column_unit`: a demand of 1 for product 5 asks for
/// about 0.4 / (row_unit · column_unit) of process 6.
fn loop_in_units(n: usize, row_unit: f64, column_unit: f64) -> Csc {
    let value = |i: usize, j: usize, v: f64| {
        let row = if i == 5 { row_unit } else { 1.0 };
        let column = if j == 6 { column_unit } else { 1.0 };
        (i, j, v * row * column)
    };
    let entries = (0..n)
        .flat_map(|j| [value(j, j, 1.0), value((j + 1) % n, j, -0.4), value((j + 7) % n, j, -0.2)]);
    Csc::from_triplets(n, entries.collect())
}

#[test]
fn the_largest_demand_is_solved() {
    let a = loop_in_units(200, 1.0, 1.0);
    for solver in ["fastlca-f64", "fastlca-mixed"] {
        for (k, transpose) in [(1, false), (1, true), (8, false), (8, true)] {
            let mut b = vec![0f64; a.n()];
            // (answers a little above the demand would leave the range of f64)
            b[5] = f64::MAX;
            b[6] = -0.4 * f64::MAX;
            b[12] = -0.2 * f64::MAX;
            if transpose {
                b.fill(0.0);
                b[5] = f64::MAX;
                b[4] = -0.4 * f64::MAX;
                b[198] = -0.2 * f64::MAX;
            }
            let sym = Symbolic::new(&a, &opts(solver)).unwrap();
            let factors = sym.factor(&a).unwrap();
            let mut x = b.repeat(k);
            let solved =
                if transpose { factors.solve_transposed(&mut x) } else { factors.solve(&mut x) };
            solved.unwrap();
            for x in x.chunks_exact(a.n()) {
                assert!((x[5] / f64::MAX - 1.0).abs() < 1e-12, "{solver} {transpose}: {}", x[5]);
                assert!(x.iter().all(|v| v.is_finite()), "{solver} k={k} transpose={transpose}");
            }
        }
    }
}

/// A demand of any size has the answer of a demand of 1 times its size, whichever way it is
/// solved. (Every row of the smallest ones is so small that x = 0 has no error in it.)
#[test]
fn an_answer_scales_with_its_demand() {
    let a = loop_in_units(200, 1.0, 1.0);
    let unit: Vec<f64> = (0..a.n()).map(|i| if i % 9 == 5 { 1.0 } else { 0.0 }).collect();
    let mut want = unit.clone();
    let double = Symbolic::new(&a, &opts("fastlca-f64")).unwrap().factor(&a).unwrap();
    double.solve(&mut want).unwrap();
    let right = |x: &[f64], size: f64, tolerance: f64, label: &str| {
        for (x, want) in x.chunks_exact(a.n()).flat_map(|x| x.iter().zip(&want)) {
            assert!((x / size - want).abs() <= tolerance * want, "{label}, {size:e}: {x:e}");
        }
    };
    for size in [1e-300, 1e-281, 1e-155, 1e-60, 1e60, 1e155, 1e300] {
        let b: Vec<f64> = unit.iter().map(|v| v * size).collect();
        for (solver, tolerance) in
            [("fastlca-f64", 1e-12), ("fastlca-mixed", 1e-12), ("fastlca-f32", 1e-4)]
        {
            for check in [false, true] {
                let options = opts(solver).check(check);
                let lu = Symbolic::new(&a, &options).unwrap().factor(&a).unwrap();
                for k in [1, 4, 5] {
                    let mut x = b.repeat(k);
                    lu.solve(&mut x).unwrap();
                    right(&x, size, tolerance, &format!("{solver} check={check} k={k}"));
                }
            }
        }
        let mut x = b.clone();
        let solved_by = Cache::new().solve_once(&a, &mut x, &opts("fastlca-mixed"), false).unwrap();
        assert_eq!(solved_by, SolvedBy::Gmres, "{size:e}");
        right(&x, size, 1e-12, "solve_once");
        let mut x = vec![0f64; a.n()];
        let used = double.solve_perturbed(&a, &b, &mut x, 1e-13, 40).unwrap();
        assert!(used.is_some(), "solve_perturbed, {size:e}");
        right(&x, size, 1e-12, "solve_perturbed");
        let (matrices, mut xs) = (vec![a.clone(); 3], vec![vec![0f64; a.n()]; 3]);
        let (_, converged) =
            double.solve_perturbed_batch(&matrices, &b, &mut xs, 1e-13, 40).unwrap();
        assert_eq!(converged, [true; 3], "solve_perturbed_batch, {size:e}");
        xs.iter().for_each(|x| right(x, size, 1e-12, "solve_perturbed_batch"));
    }
}

/// x is 1e400 for the first product: no f64 holds it. The other columns keep their answers.
#[test]
fn an_answer_beyond_the_range_of_f64_is_an_error() {
    let mut a = loop_in_units(200, 1.0, 1.0);
    for p in a.colptr()[0]..a.colptr()[1] {
        a.values_mut()[p] *= 1e-200;
    }
    let (n, unit) = (a.n(), |i: usize, size: f64| {
        let mut b = vec![0f64; 200];
        b[i] = size;
        b
    });
    let beyond = |out: Result<(), Error>, at: usize, label: &str| {
        assert!(
            matches!(out, Err(Error::AccuracyNotReached { column, .. }) if column == at),
            "{label}: {out:?}"
        );
    };
    for solver in ["fastlca-f64", "fastlca-mixed"] {
        let lu = Symbolic::new(&a, &opts(solver)).unwrap().factor(&a).unwrap();
        for k in [2, 8] {
            let mut x: Vec<f64> = (1..k).flat_map(|_| unit(3, 1.0)).collect();
            x.extend(unit(0, 1e200));
            beyond(lu.solve(&mut x), k - 1, solver);
            assert!(x[(k - 1) * n..].iter().all(|v| v.is_nan()), "{solver} k={k}");
            assert!(x[..(k - 1) * n].iter().all(|v| v.is_finite()), "{solver} k={k}");
        }
        let mut x = unit(0, 1e200);
        beyond(Cache::new().solve_once(&a, &mut x, &opts(solver), false).map(|_| ()), 0, solver);
        let mut x = vec![0f64; n];
        let used = lu.solve_perturbed(&a, &unit(0, 1e200), &mut x, 1e-13, 40).unwrap();
        assert_eq!(used, None, "{solver}");
    }
}

/// The answer reaches 4e39, and f32 ends at 3.4e38. (9,000 products: a core so large is not
/// solved again with pivoting when a solve fails the check.)
#[test]
fn an_answer_beyond_the_range_of_f32_is_that_of_f64() {
    for n in [200, 9000] {
        for (row_unit, column_unit) in [(1e-10, 1e-30), (1e-15, 1e-25)] {
            let a = loop_in_units(n, row_unit, column_unit);
            let mut b = vec![0f64; n];
            b[5] = 1.0;
            for check in [false, true] {
                for (k, transpose) in [(1, false), (1, true), (8, false), (8, true)] {
                    let error =
                        solve_and_measure(&a, &b, k, transpose, "fastlca-mixed", check).unwrap();
                    assert!(error <= 1e-10, "n={n} check={check} k={k} {transpose}: {error:e}");
                }
            }
        }
    }
}

/// u vᵀ plus a diagonal in all rows but two has no inverse. The products of its entries are
/// exact in f64 and rounded in f32, whose factors therefore exist. `F64` refuses the matrix; what
/// `Mixed` returns as solved has to be a solution.
#[test]
fn a_matrix_only_f64_finds_singular_has_no_wrong_answer() {
    for n in [80, 300] {
        let u = |i: usize| (5000 + (i * 7919) % 4001) as f64;
        let v = |j: usize| (5000 + (j * 6007) % 3989) as f64;
        let value = |i, j| u(i) * v(j) + if i == j && i + 2 < n { 1e8 } else { 0.0 };
        let a = Csc::from_triplets(
            n,
            (0..n).flat_map(|j| (0..n).map(move |i| (i, j, value(i, j)))).collect(),
        );
        let refused = Symbolic::new(&a, &opts("fastlca-f64")).unwrap().factor(&a);
        assert!(matches!(refused, Err(Error::Singular(_))), "n={n}");
        let mut b = vec![0f64; n];
        (b[5], b[n - 1]) = (1.0, 1.0);
        for check in [false, true] {
            for (k, transpose) in [(1, false), (1, true), (8, false), (8, true)] {
                match solve_and_measure(&a, &b, k, transpose, "fastlca-mixed", check) {
                    Ok(error) => {
                        assert!(error <= 1e-10, "n={n} check={check} k={k} {transpose}: {error:e}")
                    }
                    Err(why) => assert!(
                        matches!(why, Error::Singular(_) | Error::AccuracyNotReached { .. }),
                        "n={n} check={check} k={k} {transpose}: {why}"
                    ),
                }
            }
        }
    }
}
