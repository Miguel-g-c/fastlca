//! Every public function of `iterative` on inputs it cannot solve: an error or a solve
//! that declines (`converged: false`, `None`), never a panic, and never a converged answer
//! that is not a solution.

mod common;

use fastlca_solver::iterative::{GmresPlan, GmresStats, Preconditioner};
use fastlca_solver::{Cache, Csc, Error, Options, Precision, SolvedBy, Symbolic};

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

/// The rows, columns and number of entries of `a` in another pattern: the first entry
/// below the diagonal moves to a row of its column that has none.
fn other_pattern(a: &Csc) -> Csc {
    let mut rowidx = a.rowidx().to_vec();
    let (j, p) = (0..a.n())
        .flat_map(|j| (a.colptr()[j]..a.colptr()[j + 1]).map(move |p| (j, p)))
        .find(|&(j, p)| a.rowidx()[p] > j)
        .unwrap();
    let col = &a.rowidx()[a.colptr()[j]..a.colptr()[j + 1]];
    rowidx[p] = (0..a.n()).find(|i| !col.contains(i)).unwrap();
    Csc::new(a.n(), a.colptr().to_vec(), rowidx, a.values().to_vec()).unwrap()
}

/// A loop of two processes (0 and 1) with processes outside it: 2 is solved after the
/// loop in A x = b, 3 after it in Aᵀ x = b. The plan iterates on the loop alone and
/// substitutes the rest. Their tiny diagonals and the huge entries that tie them to the
/// loop make the substitution overflow, while GMRES on the loop converges.
fn loop_with_overflow() -> Csc {
    let t = vec![
        (0, 0, 1.0),
        (1, 0, -0.5),
        (2, 0, -1e300),
        (0, 1, -0.5),
        (1, 1, 1.0),
        (2, 2, 1e-10),
        (0, 3, -1e300),
        (3, 3, 1e-10),
        (4, 4, 1.0),
        (5, 5, 1.0),
    ];
    Csc::from_triplets(6, t)
}

/// The plans every case runs on: both preconditioners, both orientations, on `small`
/// (one loop of its three rows) and on the synthetic eco(300) (substitution around its
/// loops).
fn plans() -> Vec<(String, Csc, bool, Preconditioner)> {
    let mut out = Vec::new();
    for (name, a) in [("small", small()), ("eco300", common::eco(300, 3))] {
        for transpose in [false, true] {
            for prec in [Preconditioner::Jacobi, Preconditioner::BtfGaussSeidel] {
                out.push((format!("{name} t={transpose} {prec:?}"), a.clone(), transpose, prec));
            }
        }
    }
    out
}

#[test]
fn a_zero_diagonal_entry_is_refused_by_the_plan() {
    // no entry in (1, 1)
    let a = Csc::new(3, vec![0, 2, 3, 5], vec![0, 1, 0, 1, 2], vec![1.0, -0.2, -0.5, -0.1, 1.0])
        .unwrap();
    for transpose in [false, true] {
        for prec in [Preconditioner::Jacobi, Preconditioner::BtfGaussSeidel] {
            let got = GmresPlan::new(&a, transpose, prec);
            assert!(
                matches!(got, Err(Error::MissingDiagonal { column: 1, .. })),
                "t={transpose} {prec:?}: {:?}",
                got.err()
            );
        }
    }
}

#[test]
fn a_solve_checks_the_matrix_and_the_vectors() {
    for (label, a, transpose, prec) in plans() {
        let n = a.n();
        let mut plan = GmresPlan::new(&a, transpose, prec).unwrap();
        // (every product demanded, so that GMRES runs on the loops)
        let b = vec![1.0; n];
        let solve = |plan: &mut GmresPlan, m: &Csc, b: &[f64], x: &mut [f64]| {
            plan.solve(m, b, x, 1e-14, 30, 100)
        };
        // the answer it gives when nothing is wrong
        let mut x = vec![0.0; n];
        let st = solve(&mut plan, &a, &b, &mut x).unwrap();
        assert!(st.converged, "{label}: {st:?}");
        // another pattern with the same counts, and patterns with other counts
        let same_counts = other_pattern(&a);
        assert_eq!((same_counts.n(), same_counts.nnz()), (n, a.nnz()));
        let other_counts = if n == 3 { common::eco(300, 3) } else { small() };
        let untouched = |x: &[f64]| x.iter().all(|&v| v == 7.0);
        for m in [&same_counts, &other_counts] {
            let mut x = vec![7.0; n];
            let got = solve(&mut plan, m, &b, &mut x);
            assert!(matches!(got, Err(Error::PatternMismatch)), "{label}: {got:?}");
            assert!(untouched(&x), "{label}: x was changed");
        }
        // vectors of other lengths, untouched
        for len in [0, n - 1, n + 1, 2 * n] {
            let mut x = vec![7.0; n];
            let got = solve(&mut plan, &a, &vec![1.0; len], &mut x);
            assert!(
                matches!(got, Err(Error::DimensionMismatch { expected, got, .. }) if expected == n && got == len),
                "{label}: b of {len}: {got:?}"
            );
            assert!(untouched(&x), "{label}: x was changed");
            let mut x = vec![7.0; len];
            let got = solve(&mut plan, &a, &b, &mut x);
            assert!(
                matches!(got, Err(Error::DimensionMismatch { expected, got, .. }) if expected == n && got == len),
                "{label}: x of {len}: {got:?}"
            );
            assert!(untouched(&x), "{label}: x was changed");
        }
        // NaN and infinity in b, then in the matrix
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut c = b.clone();
            c[n - 1] = bad;
            let mut x = vec![7.0; n];
            let got = solve(&mut plan, &a, &c, &mut x);
            assert!(
                matches!(got, Err(Error::NonFiniteRhs { column: 0, .. })),
                "{label}: {bad} in b: {got:?}"
            );
            assert!(untouched(&x), "{label}: x was changed");
            for p in [0, a.nnz() / 2, a.nnz() - 1] {
                let mut m = a.clone();
                m.values_mut()[p] = bad;
                let mut x = vec![7.0; n];
                let got = solve(&mut plan, &m, &b, &mut x);
                assert!(
                    matches!(got, Err(Error::NonFiniteMatrix)),
                    "{label}: {bad} at {p}: {got:?}"
                );
                assert!(untouched(&x), "{label}: x was changed");
            }
        }
        // a stored 0.0 on the diagonal of any column, in a loop or not: GMRES declines, the
        // caller factorizes
        for j in 0..n {
            let mut m = a.clone();
            let p = (m.colptr()[j]..m.colptr()[j + 1]).find(|&p| m.rowidx()[p] == j).unwrap();
            m.values_mut()[p] = 0.0;
            let mut y = vec![0.0; n];
            let st = solve(&mut plan, &m, &b, &mut y).unwrap();
            assert!(!st.converged, "{label}: 0.0 in ({j}, {j}): {st:?}");
        }
        // the plan still gives its answer after all that
        let mut y = vec![0.0; n];
        let again = solve(&mut plan, &a, &b, &mut y).unwrap();
        assert!(again.converged && y == x, "{label}: {again:?}");
    }
}

#[test]
fn any_budget_is_taken() {
    // the basis is sized by restart.min(max_mv): an unbounded restart with a budget of
    // 100 products is a basis of 100 vectors, not one that no allocation can hold
    let a = Csc::from_triplets(2, vec![(0, 0, 10.0), (1, 0, -0.2), (0, 1, -0.5), (1, 1, 10.0)]);
    let mut plan = GmresPlan::new(&a, false, Preconditioner::Jacobi).unwrap();
    let mut x = vec![0.0; 2];
    let st = plan.solve(&a, &[1.0, 1.0], &mut x, 1e-14, usize::MAX, 100).unwrap();
    assert!(st.converged && st.matvecs <= 4, "{st:?}");
    let sizes = [0, 1, 2, usize::MAX];
    for (label, a, transpose, prec) in plans() {
        let n = a.n();
        let mut plan = GmresPlan::new(&a, transpose, prec).unwrap();
        let b = vec![1.0; n];
        for restart in sizes {
            for max_mv in sizes {
                let mut x = vec![0.0; n];
                let st: GmresStats = plan.solve(&a, &b, &mut x, 1e-14, restart, max_mv).unwrap();
                assert!(
                    st.matvecs <= max_mv,
                    "{label}: restart {restart}, max_mv {max_mv}: {st:?}"
                );
                if restart == usize::MAX && max_mv == usize::MAX {
                    // a basis no allocation can hold: declined before the first product
                    assert!(!st.converged && st.matvecs == 0, "{label}: {st:?}");
                }
                if st.converged {
                    assert!(
                        common::backward_error(&a, &x, &b, transpose) < 1e-13,
                        "{label}: restart {restart}, max_mv {max_mv}"
                    );
                }
            }
        }
    }
}

/// The substitution around the loop overflows: the answer is not a converged one.
#[test]
fn an_overflow_outside_the_loop_is_not_converged() {
    let a = loop_with_overflow();
    for transpose in [false, true] {
        for prec in [Preconditioner::Jacobi, Preconditioner::BtfGaussSeidel] {
            let mut plan = GmresPlan::new(&a, transpose, prec).unwrap();
            let mut x = vec![0.0; 6];
            let st =
                plan.solve(&a, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], &mut x, 1e-14, 30, 100).unwrap();
            assert!(!st.converged, "t={transpose} {prec:?}: {st:?} with x {x:?}");
            // without the huge entries the same plan solves it
            let mut m = a.clone();
            m.values_mut().iter_mut().filter(|v| v.abs() > 1e100).for_each(|v| *v = -0.5);
            let mut x = vec![0.0; 6];
            let st =
                plan.solve(&m, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], &mut x, 1e-14, 30, 100).unwrap();
            assert!(
                st.converged && x.iter().all(|v| v.is_finite()),
                "t={transpose} {prec:?}: {st:?}"
            );
        }
    }
}

#[test]
fn the_automatic_preconditioner_and_threads_take_any_matrix_and_count() {
    for a in [Csc::new(0, vec![0], vec![], vec![]).unwrap(), small(), common::eco(300, 3)] {
        let prec = Preconditioner::Auto;
        let mut plan = GmresPlan::new(&a, false, prec).unwrap();
        for t in [0, 1, 4, usize::MAX] {
            plan.set_threads(t);
        }
        let n = a.n();
        let b = vec![1.0; n];
        let mut x = vec![0.0; n];
        let st = plan.solve(&a, &b, &mut x, 1e-14, 30, 100).unwrap();
        assert!(st.converged, "n = {n}: {st:?}");
    }
}

/// The factors of `small` with one value moved, as the preconditioner of the perturbed solves.
fn perturbed_setup() -> (Csc, fastlca_solver::Factorization) {
    let a = small();
    let lu = Symbolic::new(&a, &Options::new(Precision::F64)).unwrap().factor(&a).unwrap();
    let mut near = a.clone();
    near.values_mut()[1] = -0.21;
    (near, lu)
}

#[test]
fn perturbed_solves_check_their_vectors() {
    let (near, lu) = perturbed_setup();
    let b = vec![1.0, 0.0, 0.0];
    let mut x = vec![0.0; 3];
    assert!(matches!(lu.solve_perturbed(&near, &b, &mut x, 1e-13, 40), Ok(Some(_))));
    for len in [0, 2, 4] {
        let got = lu.solve_perturbed(&near, &vec![1.0; len], &mut [0.0; 3], 1e-13, 40);
        assert!(
            matches!(got, Err(Error::DimensionMismatch { expected: 3, got, .. }) if got == len),
            "b of {len}: {got:?}"
        );
        let got = lu.solve_perturbed(&near, &b, &mut vec![0.0; len], 1e-13, 40);
        assert!(
            matches!(got, Err(Error::DimensionMismatch { expected: 3, got, .. }) if got == len),
            "x of {len}: {got:?}"
        );
    }
    // NaN or infinity anywhere in b or in the matrix: refused before anything is
    // computed, x untouched
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for i in 0..3 {
            let mut c = b.clone();
            c[i] = bad;
            let mut x = vec![7.0; 3];
            let got = lu.solve_perturbed(&near, &c, &mut x, 1e-13, 40);
            assert!(
                matches!(got, Err(Error::NonFiniteRhs { column: 0, .. })),
                "{bad} in b[{i}]: {got:?}"
            );
            assert_eq!(x, [7.0; 3]);
        }
        for p in 0..near.nnz() {
            let mut m = near.clone();
            m.values_mut()[p] = bad;
            let mut x = vec![7.0; 3];
            let got = lu.solve_perturbed(&m, &b, &mut x, 1e-13, 40);
            assert!(matches!(got, Err(Error::NonFiniteMatrix)), "{bad} at {p}: {got:?}");
            assert_eq!(x, [7.0; 3]);
        }
    }
    // a NaN the residual would never read: its column meets a zero of x (A = [1 NaN; 0 1],
    // b = [1 0], preconditioned by the LU of [1 0.5; 0 1]). Only the scan of the matrix
    // refuses it: the iteration alone would accept x = [1 0]
    let near_lu = Csc::from_triplets(2, vec![(0, 0, 1.0), (0, 1, 0.5), (1, 1, 1.0)]);
    let lu2 =
        Symbolic::new(&near_lu, &Options::new(Precision::F64)).unwrap().factor(&near_lu).unwrap();
    let a = Csc::from_triplets(2, vec![(0, 0, 1.0), (0, 1, f64::NAN), (1, 1, 1.0)]);
    let mut x = vec![0.0; 2];
    let got = lu2.solve_perturbed(&a, &[1.0, 0.0], &mut x, 1e-13, 40);
    assert!(matches!(got, Err(Error::NonFiniteMatrix)), "{got:?}");
    assert_eq!(x, [0.0; 2]);
    for max_it in [0, 1, usize::MAX] {
        assert!(lu.solve_perturbed(&near, &b, &mut [0.0; 3], 1e-13, max_it).is_ok());
    }
}

/// `Factorization::solve_perturbed` and `solve_perturbed_batch` are the closure forms of
/// `iterative` with the factors alone as the preconditioner: the same counts and the
/// same bits, for one draw and for a batch. (Each form has a factorization of its own,
/// made the same way, and both see the same sequence of calls: a mixed-precision
/// factorization changes what its solves use as it goes, so one factorization asked
/// twice may not give the same bits.)
#[test]
fn the_perturbed_solves_are_the_closure_forms_with_the_factors_alone() {
    // (with a tight check tolerance a solve through the check refines, so a method that
    // preconditioned with the checked solve would give other bits there)
    for options in [
        Options::new(Precision::Mixed),
        Options::new(Precision::F64).check_tolerance(Options::TIGHT_TOLERANCE),
    ] {
        perturbed_solves_match_the_closure_forms(&options);
    }
}

fn perturbed_solves_match_the_closure_forms(options: &Options) {
    use fastlca_solver::iterative::{solve_perturbed_batch_with, solve_perturbed_with};
    let a = fastlca_test_matrices::dense(400, 0.134, 11);
    let factor = || Symbolic::new(&a, options).unwrap().factor(&a).unwrap();
    let (lu, lu2) = (factor(), factor());
    let draw = |k: usize| {
        let mut m = a.clone();
        for (p, v) in m.values_mut().iter_mut().enumerate() {
            if (p + k).is_multiple_of(3) {
                *v *= 1.0 + 0.001 * (k as f64 + 1.0);
            }
        }
        m
    };
    let b: Vec<f64> = (0..a.n()).map(|i| ((i * 7919) % 23) as f64 - 11.0).collect();
    let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let (mut x0, mut again) = (b.clone(), b.clone());
    lu.solve(&mut x0).unwrap();
    lu2.solve(&mut again).unwrap();
    assert!(bits(&x0) == bits(&again), "{options:?}");

    let m = draw(0);
    let (mut x1, mut x2) = (x0.clone(), x0.clone());
    let by_method = lu.solve_perturbed(&m, &b, &mut x1, 1e-14, 60).unwrap();
    let by_closure =
        solve_perturbed_with(&m, |v| lu2.solve_without_check(v), &b, &mut x2, 1e-14, 60).unwrap();
    assert!(by_method.is_some(), "the draw converges: {options:?}");
    assert_eq!(by_method, by_closure, "{options:?}");
    assert!(bits(&x1) == bits(&x2), "one draw: other bits, {options:?}");

    let matrices: Vec<Csc> = (0..4).map(draw).collect();
    let (mut xs1, mut xs2) = (vec![x0.clone(); 4], vec![x0.clone(); 4]);
    let by_method = lu.solve_perturbed_batch(&matrices, &b, &mut xs1, 1e-14, 80).unwrap();
    let by_closure = solve_perturbed_batch_with(
        &matrices,
        |v| lu2.solve_without_check(v),
        &b,
        &mut xs2,
        1e-14,
        80,
    )
    .unwrap();
    assert!(by_method.1.iter().all(|&ok| ok), "every draw converges: {by_method:?}, {options:?}");
    assert_eq!(by_method, by_closure, "{options:?}");
    for d in 0..4 {
        assert!(bits(&xs1[d]) == bits(&xs2[d]), "draw {d} of the batch: other bits, {options:?}");
    }
}

/// A batch only shares the calls of the preconditioner: with one that treats each column
/// alone, every draw ends as the single form ends it, with the same bits, and the batch
/// calls it as often as the draw that takes the most. The draws end at different steps:
/// one is solved from the start, one overflows, one needs more than a cycle of GMRES (20
/// steps), and the small budgets end some of them in the middle.
#[test]
fn a_draw_of_a_batch_is_the_single_solve() {
    use fastlca_solver::iterative::{solve_perturbed_batch_with, solve_perturbed_with};
    let a = common::eco(1500, 41);
    let n = a.n();
    let lu = Symbolic::new(&a, &Options::new(Precision::F64)).unwrap().factor(&a).unwrap();
    let moved = |amount: f64| {
        let mut m = a.clone();
        for (p, v) in m.values_mut().iter_mut().enumerate() {
            *v *= 1.0 + amount * ((p * 7919 % 2001) as f64 / 1000.0 - 1.0);
        }
        m
    };
    let mut overflow = a.clone();
    overflow.values_mut().iter_mut().for_each(|v| *v *= 1e300);
    let draws = [moved(0.4), a.clone(), moved(1e-6), overflow, moved(0.05), moved(0.2)];
    let mut demand = vec![0.0; n];
    demand[n / 3] = 1.0;
    demand[n - 1] = 2.0;
    let mut solution = demand.clone();
    lu.solve(&mut solution).unwrap();
    let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for (b, start) in [(&demand, &solution), (&demand, &vec![0.0; n]), (&vec![0.0; n], &solution)] {
        for max_solves in [0, 1, 3, 200] {
            let single: Vec<_> = draws
                .iter()
                .map(|m| {
                    let (mut x, mut calls) = (start.clone(), 0);
                    let counted = |v: &mut [f64]| {
                        calls += 1;
                        lu.solve_without_check(v)
                    };
                    (
                        solve_perturbed_with(m, counted, b, &mut x, 1e-14, max_solves).unwrap(),
                        x,
                        calls,
                    )
                })
                .collect();
            let mut xs = vec![start.clone(); draws.len()];
            let by_column = |block: &mut [f64]| {
                block.chunks_exact_mut(n).try_for_each(|v| lu.solve_without_check(v))
            };
            let (applications, converged) =
                solve_perturbed_batch_with(&draws, by_column, b, &mut xs, 1e-14, max_solves)
                    .unwrap();
            assert_eq!(
                applications,
                single.iter().map(|s| s.2).max().unwrap(),
                "at most {max_solves}"
            );
            for (d, (used, x, calls)) in single.iter().enumerate() {
                assert_eq!(
                    converged[d],
                    used.is_some(),
                    "draw {d}, at most {max_solves}: the single form took {used:?}"
                );
                assert!(bits(&xs[d]) == bits(x), "draw {d}, at most {max_solves}: other bits");
                assert!(
                    used.is_none_or(|used| used == *calls) && *calls <= max_solves,
                    "draw {d}: {used:?}, {calls} calls"
                );
            }
            if max_solves == 200 && b[n - 1] != 0.0 {
                assert_eq!(converged, [true, true, true, false, true, true]);
                assert!(applications > 21, "no draw restarted: {applications} applications");
            }
        }
    }
}

/// A step that meets numbers whose squares are out of range ends its cycle, and the steps
/// before it still count. (The factors are those of the identity; the first two rows take
/// two steps, and the second step meets the 1e200 of the third.)
#[test]
fn an_overflow_keeps_the_steps_before_it() {
    let identity = Csc::from_triplets(3, (0..3).map(|i| (i, i, 1.0)).collect());
    let lu =
        Symbolic::new(&identity, &Options::new(Precision::F64)).unwrap().factor(&identity).unwrap();
    let a = Csc::from_triplets(
        3,
        vec![(0, 0, -1.001), (2, 0, 1e200), (1, 1, -0.999), (2, 1, -1e200), (2, 2, 1.0)],
    );
    let b = [1.0, 1.0, 0.0];
    for max_solves in [2, 3, 40] {
        let mut x = [0.0; 3];
        assert_eq!(lu.solve_perturbed(&a, &b, &mut x, 1e-2, max_solves).unwrap(), Some(2));
        assert!(a.componentwise_backward_error(&x, &b, &mut [0.0; 3], false) <= 1e-2, "{x:?}");
        let mut xs = [vec![0.0; 3], vec![0.0; 3]];
        assert_eq!(
            lu.solve_perturbed_batch(&[a.clone(), identity.clone()], &b, &mut xs, 1e-2, max_solves)
                .unwrap(),
            (2, vec![true, true])
        );
    }
}

#[test]
fn perturbed_batches_check_their_sizes() {
    let (near, lu) = perturbed_setup();
    let b = vec![1.0, 0.0, 0.0];
    let ok = lu
        .solve_perturbed_batch(
            &[near.clone(), near.clone()],
            &b,
            &mut vec![vec![0.0; 3]; 2],
            1e-13,
            80,
        )
        .unwrap();
    assert_eq!(ok.1, [true, true]);
    // an empty batch
    let got = lu.solve_perturbed_batch(&[], &b, &mut [], 1e-13, 80).unwrap();
    assert_eq!(got, (0, vec![]));
    // as many starting points as matrices
    for k in [0, 1, 3] {
        let got = lu.solve_perturbed_batch(
            &[near.clone(), near.clone()],
            &b,
            &mut vec![vec![0.0; 3]; k],
            1e-13,
            80,
        );
        assert!(
            matches!(got, Err(Error::DimensionMismatch { expected: 2, got, .. }) if got == k),
            "{k} starting points: {got:?}"
        );
    }
    // a starting point, the right-hand side or a matrix of another size
    let mut xs = vec![vec![0.0; 3], vec![0.0; 4]];
    let got = lu.solve_perturbed_batch(&[near.clone(), near.clone()], &b, &mut xs, 1e-13, 80);
    assert!(matches!(got, Err(Error::DimensionMismatch { expected: 3, got: 4, .. })), "{got:?}");
    let got = lu.solve_perturbed_batch(
        std::slice::from_ref(&near),
        &[1.0; 2],
        &mut [vec![0.0; 3]],
        1e-13,
        80,
    );
    assert!(matches!(got, Err(Error::DimensionMismatch { expected: 3, got: 2, .. })), "{got:?}");
    let bigger = common::eco(300, 3);
    let got = lu.solve_perturbed_batch(
        &[near.clone(), bigger],
        &b,
        &mut vec![vec![0.0; 3]; 2],
        1e-13,
        80,
    );
    assert!(matches!(got, Err(Error::DimensionMismatch { expected: 3, got: 300, .. })), "{got:?}");
    // NaN or infinity in b or in any matrix: refused before anything is computed
    for bad in [f64::NAN, f64::INFINITY] {
        let mut xs = vec![vec![7.0; 3]; 2];
        let got = lu.solve_perturbed_batch(
            &[near.clone(), near.clone()],
            &[1.0, bad, 0.0],
            &mut xs,
            1e-13,
            80,
        );
        assert!(matches!(got, Err(Error::NonFiniteRhs { column: 0, .. })), "{bad} in b: {got:?}");
        assert_eq!(xs, vec![vec![7.0; 3]; 2]);
        let mut m = near.clone();
        m.values_mut()[2] = bad;
        let got = lu.solve_perturbed_batch(&[near.clone(), m], &b, &mut xs, 1e-13, 80);
        assert!(matches!(got, Err(Error::NonFiniteMatrix)), "{bad} in the second matrix: {got:?}");
        assert_eq!(xs, vec![vec![7.0; 3]; 2]);
    }
    for max_solves in [0, 1, usize::MAX] {
        assert!(
            lu.solve_perturbed_batch(
                std::slice::from_ref(&near),
                &b,
                &mut [vec![0.0; 3]],
                1e-13,
                max_solves
            )
            .is_ok()
        );
    }
}

/// A stored 0.0 on the diagonal: GMRES declines and the one-shot solve factorizes, with
/// the right answer.
#[test]
fn a_stored_zero_on_the_diagonal_is_factorized_by_the_one_shot_solve() {
    // the cycle of zero_diagonal_falls_back_to_lu (tests/once.rs), with every diagonal
    // entry stored as 0.0
    let n = 50;
    let mut t: Vec<(usize, usize, f64)> =
        (0..n).map(|j| ((j + 1) % n, j, 2.0 + j as f64)).collect();
    t.extend((0..n).map(|j| (j, j, 0.0)));
    let a = Csc::from_triplets(n, t);
    assert_eq!(a.nnz(), 2 * n);
    let b: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mut x = b.clone();
    let via = Cache::new().solve_once(&a, &mut x, &common::opts("fastlca-f64"), false).unwrap();
    assert_eq!(via, SolvedBy::NewFactorization);
    assert!(common::backward_error(&a, &x, &b, false) < 1e-14);
}

/// `solve_values` is `solve` without the comparison of the pattern: the same bits for
/// the same values, and another number of values is another pattern.
#[test]
fn solve_values_is_solve_from_the_values() {
    for (label, a, transpose, prec) in plans() {
        let n = a.n();
        let b = vec![1.0; n];
        let (mut p, mut q) = (
            GmresPlan::new(&a, transpose, prec).unwrap(),
            GmresPlan::new(&a, transpose, prec).unwrap(),
        );
        // the values of a draw, written into the matrix in place
        let mut m = a.clone();
        m.values_mut()
            .iter_mut()
            .enumerate()
            .for_each(|(k, v)| *v *= 1.0 + 0.01 * ((k % 7) as f64 - 3.0) / 3.0);
        let (mut x, mut y) = (vec![0.0; n], vec![0.0; n]);
        let s = p.solve(&m, &b, &mut x, 1e-14, 30, 100).unwrap();
        let t = q.solve_values(m.values(), &b, &mut y, 1e-14, 30, 100).unwrap();
        assert!(s.converged, "{label}: {s:?}");
        assert_eq!(
            (s.matvecs, s.backward_error.to_bits(), s.converged),
            (t.matvecs, t.backward_error.to_bits(), t.converged),
            "{label}"
        );
        assert!(x.iter().zip(&y).all(|(u, v)| u.to_bits() == v.to_bits()), "{label}: other bits");
        // another number of values
        for len in [0, a.nnz() - 1, a.nnz() + 1] {
            let got = q.solve_values(&vec![1.0; len], &b, &mut vec![0.0; n], 1e-14, 30, 100);
            assert!(matches!(got, Err(Error::PatternMismatch)), "{label}: {len} values: {got:?}");
        }
        // and the other checks of `solve`
        let got = q.solve_values(m.values(), &b[1..], &mut vec![0.0; n], 1e-14, 30, 100);
        assert!(
            matches!(got, Err(Error::DimensionMismatch { expected, got, .. }) if expected == n && got == n - 1),
            "{label}: {got:?}"
        );
        let got = q.solve_values(m.values(), &b, &mut vec![0.0; n + 1], 1e-14, 30, 100);
        assert!(
            matches!(got, Err(Error::DimensionMismatch { expected, got, .. }) if expected == n && got == n + 1),
            "{label}: {got:?}"
        );
        let mut c = b.clone();
        c[0] = f64::NAN;
        assert!(
            matches!(
                q.solve_values(m.values(), &c, &mut vec![0.0; n], 1e-14, 30, 100),
                Err(Error::NonFiniteRhs { column: 0, .. })
            ),
            "{label}"
        );
        let mut v = m.values().to_vec();
        v[a.nnz() / 2] = f64::INFINITY;
        assert!(
            matches!(
                q.solve_values(&v, &b, &mut vec![0.0; n], 1e-14, 30, 100),
                Err(Error::NonFiniteMatrix)
            ),
            "{label}"
        );
        let st = q
            .solve_values(m.values(), &b, &mut vec![0.0; n], 1e-14, usize::MAX, usize::MAX)
            .unwrap();
        assert!(!st.converged && st.matvecs == 0, "{label}: {st:?}");
    }
}

/// A NaN tolerance accepts nothing, in every solve of the module, also where the answer
/// would be exact (a zero right-hand side, a system solved by substitution alone): the
/// solve declines at once, with no product and `x` untouched. An infinite one accepts
/// anything: the caller asked for it.
#[test]
fn a_nan_tolerance_converges_nowhere() {
    for (label, a, transpose, prec) in plans() {
        let n = a.n();
        let mut plan = GmresPlan::new(&a, transpose, prec).unwrap();
        for b in [vec![1.0; n], vec![0.0; n]] {
            let mut x = vec![7.0; n];
            let st = plan.solve(&a, &b, &mut x, f64::NAN, 30, 100).unwrap();
            assert!(!st.converged && st.matvecs == 0 && x == vec![7.0; n], "{label}: {st:?}");
            let st = plan.solve_values(a.values(), &b, &mut x, f64::NAN, 30, 100).unwrap();
            assert!(!st.converged && st.matvecs == 0 && x == vec![7.0; n], "{label}: {st:?}");
            let st = plan.solve(&a, &b, &mut vec![0.0; n], f64::INFINITY, 30, 100).unwrap();
            assert!(st.converged, "{label}: {st:?}");
        }
    }
    // the substitution alone: the demand of a process on no loop and fed by none
    let a = loop_with_overflow();
    let mut b = vec![0.0; 6];
    b[4] = 1.0;
    for tol in [1e-14, f64::NAN] {
        let st = GmresPlan::new(&a, false, Preconditioner::BtfGaussSeidel)
            .unwrap()
            .solve(&a, &b, &mut [0.0; 6], tol, 30, 100)
            .unwrap();
        assert_eq!((st.converged, st.matvecs), (!tol.is_nan(), 0), "tol {tol}: {st:?}");
    }
    let (near, lu) = perturbed_setup();
    for b in [[1.0, 0.0, 0.0], [0.0; 3]] {
        let mut x = vec![7.0; 3];
        let got = lu.solve_perturbed(&near, &b, &mut x, f64::NAN, 40);
        assert!(matches!(got, Ok(None)) && x == [7.0; 3], "b {b:?}: {got:?}");
        let mut xs = vec![vec![7.0; 3]; 2];
        let got =
            lu.solve_perturbed_batch(&[near.clone(), near.clone()], &b, &mut xs, f64::NAN, 80);
        assert!(
            matches!(got, Ok((0, ref ok)) if ok == &[false, false]) && xs == vec![vec![7.0; 3]; 2],
            "b {b:?}: {got:?}"
        );
    }
}

/// `loops` counts the loops GMRES ran on: none for a demand that reaches no loop (the
/// answer is substitution alone, exact), one for a demand on the loop, also when the
/// starting x already solves it and no product is made.
#[test]
fn the_stats_count_the_loops_gmres_ran_on() {
    let mut a = loop_with_overflow();
    a.values_mut().iter_mut().filter(|v| v.abs() > 1e100).for_each(|v| *v = -0.5);
    for transpose in [false, true] {
        for prec in [Preconditioner::Jacobi, Preconditioner::BtfGaussSeidel] {
            let mut plan = GmresPlan::new(&a, transpose, prec).unwrap();
            let mut x = vec![0.0; 6];
            let st =
                plan.solve(&a, &[0.0, 0.0, 0.0, 0.0, 2.0, 0.0], &mut x, 1e-14, 30, 100).unwrap();
            assert!(
                st.converged
                    && st.loops == 0
                    && st.matvecs == 0
                    && x == [0.0, 0.0, 0.0, 0.0, 2.0, 0.0],
                "t={transpose} {prec:?}: {st:?}"
            );
            let b = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            let mut x = vec![0.0; 6];
            let st = plan.solve(&a, &b, &mut x, 1e-14, 30, 100).unwrap();
            assert!(
                st.converged && st.loops == 1 && st.matvecs > 0,
                "t={transpose} {prec:?}: {st:?}"
            );
            let again = plan.solve(&a, &b, &mut x, 1e-14, 30, 100).unwrap();
            assert!(
                again.converged && again.loops == 1 && again.matvecs == 0,
                "t={transpose} {prec:?}: {again:?}"
            );
        }
    }
}

/// An iterate that is not finite is not converged, whatever its backward error says: a
/// starting point of 1e308 makes the residual overflow, and the error measured from it
/// is 0.
#[test]
fn a_non_finite_iterate_is_not_converged() {
    let a = Csc::from_triplets(2, vec![(0, 0, 10.0), (1, 0, -0.2), (0, 1, -0.5), (1, 1, 10.0)]);
    for prec in [Preconditioner::Jacobi, Preconditioner::BtfGaussSeidel] {
        let mut plan = GmresPlan::new(&a, false, prec).unwrap();
        let mut x = vec![1e308; 2];
        let st = plan.solve(&a, &[1.0, 1.0], &mut x, 1e-14, 30, 100).unwrap();
        assert!(!st.converged, "{prec:?}: {st:?} with x {x:?}");
    }
}

/// `set_check_finite(false)` takes the scan for NaN and infinity away and nothing else: a
/// solve of finite values gives the same bits, a NaN or an infinity is no error and no
/// panic, the sizes are still checked, and `true` brings the errors back.
#[test]
fn without_the_finite_check_a_nan_is_no_error() {
    for (name, a, transpose, prec) in plans() {
        let n = a.n();
        let b = vec![1.0; n];
        let mut plan = GmresPlan::new(&a, transpose, prec).unwrap();
        let mut checked = vec![0.0; n];
        let with = plan.solve(&a, &b, &mut checked, 1e-14, 30, 200).unwrap();
        plan.set_check_finite(false);
        let mut x = vec![0.0; n];
        let without = plan.solve(&a, &b, &mut x, 1e-14, 30, 200).unwrap();
        assert!(with.converged && with.matvecs == without.matvecs, "{name}: {with:?} {without:?}");
        assert!(
            x.iter().zip(&checked).all(|(p, q)| p.to_bits() == q.to_bits()),
            "{name}: other bits"
        );

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bb = b.clone();
            bb[n / 2] = bad;
            let mut ab = a.clone();
            ab.values_mut()[a.nnz() / 2] = bad;
            for (m, rhs) in [(&a, &bb), (&ab, &b)] {
                let mut x = vec![0.0; n];
                assert!(
                    plan.solve(m, rhs, &mut x, 1e-14, 30, 200).is_ok(),
                    "{name}: {bad} is an error"
                );
                assert!(
                    plan.solve_values(m.values(), rhs, &mut x, 1e-14, 30, 200).is_ok(),
                    "{name}: {bad} is an error"
                );
            }
            assert!(
                matches!(
                    plan.solve(&ab, &b[1..], &mut x, 1e-14, 30, 200),
                    Err(Error::DimensionMismatch { .. })
                ),
                "{name}"
            );
            plan.set_check_finite(true);
            assert!(
                matches!(
                    plan.solve(&a, &bb, &mut x, 1e-14, 30, 200),
                    Err(Error::NonFiniteRhs { column: 0, .. })
                ),
                "{name}"
            );
            assert!(
                matches!(plan.solve(&ab, &b, &mut x, 1e-14, 30, 200), Err(Error::NonFiniteMatrix)),
                "{name}"
            );
            plan.set_check_finite(false);
        }
    }
}

/// A dense table of 2,000 rows (all one loop, 1.2 million entries) that buys from 400
/// suppliers outside it, 200 numbered before the table and 200 after: the loop's columns
/// hold entries in rows outside it, and its product is split over several tasks with
/// several threads.
fn table_with_suppliers() -> Csc {
    let table = fastlca_test_matrices::dense(2000, 0.3, 5);
    let (m, before) = (table.n(), 200);
    let mut t = Vec::with_capacity(table.nnz() + 2 * m + 400);
    for j in 0..m {
        t.extend(
            (table.colptr()[j]..table.colptr()[j + 1])
                .map(|p| (before + table.rowidx()[p], before + j, table.values()[p])),
        );
        // each process of the table buys from one supplier, before or after it
        let supplier = if j % 2 == 0 { j % before } else { before + m + j % 200 };
        t.push((supplier, before + j, -0.01));
    }
    t.extend((0..before).chain(before + m..before + m + 200).map(|i| (i, i, 1.0)));
    Csc::from_triplets(m + 400, t)
}

/// A loop whose product is split (a million entries or more in its columns, 4 threads):
/// Aᵀ computes each row of a product in one task, so it gives the bits of one thread; A
/// sums the tasks' parts in another order than one thread does, so it agrees to
/// rounding: both answers are accurate on the whole matrix.
#[test]
fn a_split_product_of_a_loop_keeps_the_answer() {
    let a = table_with_suppliers();
    assert!(a.nnz() > 1_000_000 + 2 * 2000);
    let b: Vec<f64> = (0..a.n()).map(|i| 1.0 + (i % 7) as f64).collect();
    for transpose in [false, true] {
        let solve = |threads: usize| {
            let mut plan = GmresPlan::new(&a, transpose, Preconditioner::Auto).unwrap();
            plan.set_threads(threads);
            let mut x = vec![0.0; a.n()];
            let st = plan.solve(&a, &b, &mut x, 1e-15, 60, 150).unwrap();
            assert!(st.converged && st.loops == 1, "t={transpose}, {threads} threads: {st:?}");
            let e = common::backward_error(&a, &x, &b, transpose);
            assert!(e <= 1e-12, "t={transpose}, {threads} threads: backward error {e:.1e}");
            x
        };
        let (one, four) = (solve(1), solve(4));
        if transpose {
            assert!(
                one.iter().zip(&four).all(|(p, q)| p.to_bits() == q.to_bits()),
                "Aᵀ: other bits on 4 threads"
            );
        }
    }
}

/// A zero or a non-finite value on the diagonal of a loop (the finite check off for the
/// latter) makes GMRES decline, under both preconditioners: in a loop beside processes
/// outside it, and in a matrix that is one loop.
#[test]
fn a_zero_or_non_finite_diagonal_in_a_loop_declines() {
    let mut beside = loop_with_overflow();
    beside.values_mut().iter_mut().filter(|v| v.abs() > 1e100).for_each(|v| *v = -0.5);
    for (name, a) in [("a loop beside others", beside), ("one loop", small())] {
        let n = a.n();
        for transpose in [false, true] {
            for prec in [Preconditioner::Jacobi, Preconditioner::BtfGaussSeidel] {
                let mut plan = GmresPlan::new(&a, transpose, prec).unwrap();
                plan.set_check_finite(false);
                for bad in [0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                    // the diagonal of column 1, in the loop in both matrices
                    let mut m = a.clone();
                    let p = (m.colptr()[1]..m.colptr()[2]).find(|&p| m.rowidx()[p] == 1).unwrap();
                    m.values_mut()[p] = bad;
                    let st =
                        plan.solve(&m, &vec![1.0; n], &mut vec![0.0; n], 1e-14, 30, 100).unwrap();
                    assert!(
                        !st.converged,
                        "{name} t={transpose} {prec:?}: {bad} on the diagonal: {st:?}"
                    );
                }
            }
        }
    }
}

/// A loop that runs out of budget reports the backward error it reached, so a caller can
/// tell a near miss from a solve that went nowhere; infinity is for a decline with no
/// value to report (here the zero pivot of a process outside any loop).
#[test]
fn a_declined_loop_reports_the_backward_error_it_reached() {
    // a ring of 1,000 processes, each buying 0.999 of a unit from the next: Jacobi needs
    // far more than 10 products
    let n = 1000;
    let ring = Csc::from_triplets(
        n,
        (0..n).flat_map(|i| [(i, i, 1.0), ((i + 1) % n, i, -0.999)]).collect(),
    );
    let b: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
    for transpose in [false, true] {
        let mut plan = GmresPlan::new(&ring, transpose, Preconditioner::Jacobi).unwrap();
        let mut x = vec![0.0; n];
        let st = plan.solve(&ring, &b, &mut x, 1e-15, 10, 10).unwrap();
        assert!(
            !st.converged && st.backward_error > 1e-3 && st.backward_error < 1.0,
            "t={transpose}: {st:?}"
        );
    }
    // a chain of three processes without loops, the middle one with a stored zero pivot
    let chain = Csc::from_triplets(
        3,
        vec![(0, 0, 1.0), (1, 0, -0.5), (1, 1, 0.0), (2, 1, -0.5), (2, 2, 1.0)],
    );
    for transpose in [false, true] {
        let mut plan = GmresPlan::new(&chain, transpose, Preconditioner::Auto).unwrap();
        let st = plan.solve(&chain, &[1.0, 1.0, 1.0], &mut [0.0; 3], 1e-15, 10, 10).unwrap();
        assert!(!st.converged && st.backward_error == f64::INFINITY, "t={transpose}: {st:?}");
    }
}
