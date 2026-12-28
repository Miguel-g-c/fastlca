//! An error belongs to the solve that failed, and factorizations of one analysis share nothing
//! but the analysis: with several threads, after a failure, and through the cache.

mod common;

use common::{eco, factor, first_guess, moved, opts, permuted_rows, rel_diff, solve, weak_block};
use fastlca_solver::{Cache, Csc, Error, Factorization, Options, Precision, SolvedBy, Symbolic};

/// A failing solve gets its error while other threads solve on the same factorization,
/// and those get none of it. (The error is the value each solve returns: there is no
/// place where one thread could read another's.)
#[test]
fn errors_are_per_thread() {
    let a = eco(1500, 82);
    let n = a.n();
    let s = &factor("fastlca-f64", &a);
    std::thread::scope(|scope| {
        for t in 0..3usize {
            scope.spawn(move || {
                for q in 0..300 {
                    let mut b = vec![0f64; n];
                    b[(t * 131 + q * 7) % n] = 1.0;
                    assert!(
                        s.solve(&mut b).is_ok() && b.iter().all(|v| v.is_finite()),
                        "a valid solve saw another thread's error"
                    );
                }
            });
        }
        scope.spawn(move || {
            for q in 0..300 {
                let mut b = vec![0f64; n];
                b[q % n] = f64::NAN;
                assert!(
                    matches!(s.solve(&mut b), Err(Error::NonFiniteRhs { column: 0, .. })),
                    "failing solve {q} lost its error"
                );
            }
        });
    });
}

/// Preconditioning a far matrix changes nothing in the solver whose factors are used:
/// no rescue factorization of the other matrix is made or kept.
#[test]
fn a_far_matrix_leaves_the_kept_solver_as_it_was() {
    let a = eco(1500, 102);
    let n = a.n();
    // every off-diagonal value moved by up to 300%
    let far = moved(&a, 3.0, &mut 0x9E37_79B9_7F4A_7C15u64);
    for name in ["fastlca-f64", "fastlca-mixed"] {
        let s = factor(name, &a);
        let before = s.info();
        // a few demands on the new matrix (a parameter change, then several functional
        // units), each from the solution for the old matrix
        let demands: Vec<Vec<f64>> = (0..4)
            .map(|q| {
                let mut b = vec![0f64; n];
                b[n - 1 - q * 97] = 1.0;
                b
            })
            .collect();
        let starts: Vec<Vec<f64>> = demands.iter().map(|b| first_guess(&s, b)).collect();
        for (b, x) in demands.iter().zip(starts) {
            s.solve_perturbed(&far, b, &mut x.clone(), 1e-14, 60).unwrap();
        }
        assert_eq!(s.info(), before, "{name}");
        for q in 0..5 {
            let mut c = vec![0f64; n];
            c[(q * 293 + 11) % n] = 1.0;
            let x = first_guess(&s, &c);
            let e = a.componentwise_backward_error(&x, &c, &mut vec![0f64; n], false);
            assert!(e < 1e-13, "{name}: own matrix, demand {q}: backward error {e:e}");
        }
    }
}

/// The error of a solve belongs to the solve that failed. A failure of one
/// factorization changes nothing for another, and a failed solve leaves its own
/// factorization usable.
#[test]
fn errors_are_per_factorization() {
    let a = eco(300, 103);
    let n = a.n();
    let unit = |i: usize| {
        let mut x = vec![0f64; n];
        x[i] = 1.0;
        x
    };
    for name in ["fastlca-f64", "fastlca-mixed", "fastlca-f64-nocheck"] {
        let ok = factor(name, &a);
        let reference = first_guess(&ok, &unit(1));
        // another factorization fails on this thread: a non-finite right-hand side
        let bad = factor(name, &a);
        let mut z = vec![0f64; n];
        z[0] = f64::NAN;
        assert!(
            matches!(bad.solve(&mut z), Err(Error::NonFiniteRhs { column: 0, .. })),
            "{name}: the failing solve lost its error"
        );
        // the first is as it was, to the bit
        assert!(
            first_guess(&ok, &unit(1)) == reference,
            "{name}: changed by the failure of another"
        );
        // and its own failure leaves both usable
        assert!(
            matches!(
                ok.solve(&mut vec![f64::INFINITY; n]),
                Err(Error::NonFiniteRhs { column: 0, .. })
            ),
            "{name}"
        );
        assert!(
            first_guess(&ok, &unit(1)) == reference && first_guess(&bad, &unit(1)) == reference,
            "{name}: after both failed once"
        );
    }
}

/// Threads that solve with the kept factors at the same time each get the answer one
/// thread gets, to the bit, and no error.
#[test]
fn threads_share_the_kept_factors() {
    let a = eco(2500, 104);
    let n = a.n();
    let o = opts("fastlca-f64");
    let demand = |t: usize| {
        let mut b = vec![0f64; n];
        b[(t * 389 + 7) % n] = 1.0;
        b[n - 1 - t] = 2.0;
        b
    };
    let cache = Cache::new();
    // the first call goes through GMRES, the second factorizes and keeps the factors
    for _ in 0..2 {
        cache.solve_once(&a, &mut demand(0), &o, false).unwrap();
    }
    let alone: Vec<Vec<f64>> = (0..8)
        .map(|t| {
            let mut x = demand(t);
            assert_eq!(cache.solve_once(&a, &mut x, &o, false).unwrap(), SolvedBy::KeptFactors);
            x
        })
        .collect();
    std::thread::scope(|scope| {
        for (t, reference) in alone.iter().enumerate() {
            let (a, o, cache) = (&a, &o, &cache);
            scope.spawn(move || {
                for _ in 0..20 {
                    let mut x = demand(t);
                    let via = cache.solve_once(a, &mut x, o, false);
                    assert!(matches!(via, Ok(SolvedBy::KeptFactors)), "thread {t}: {via:?}");
                    assert!(
                        x.iter().zip(reference).all(|(p, q)| p.to_bits() == q.to_bits()),
                        "thread {t}: another answer than alone"
                    );
                }
            });
        }
    });
}

/// Two factorizations made from one analysis share the analysis and nothing else. Each
/// answers for the matrix it factorized, to the bit of one that was analyzed alone, also
/// when the rows had to be aligned.
#[test]
fn factorizations_of_one_analysis_do_not_share_numbers() {
    let plain = eco(1500, 111);
    for (label, a) in [("plain", plain.clone()), ("rows out of order", permuted_rows(&plain, 5))] {
        let n = a.n();
        let mut m = a.clone();
        m.values_mut().iter_mut().step_by(3).for_each(|v| *v *= 1.001);
        let mut b = vec![0f64; n];
        b[n / 2] = 1.0;
        b[7] = -2.0;
        for name in ["fastlca-f64", "fastlca-mixed", "fastlca-f32"] {
            let alone = |mat: &Csc, transpose: bool| {
                let mut x = b.clone();
                solve(&factor(name, mat), &mut x, transpose).unwrap();
                x
            };
            let first = factor(name, &a);
            let second = first.symbolic().factor(&m).unwrap();
            assert!(second.symbolic().ptr_eq(first.symbolic()));
            assert!(
                first.is_factor_of(&a)
                    && !first.is_factor_of(&m)
                    && second.is_factor_of(&m)
                    && !second.is_factor_of(&a),
                "{label} {name}"
            );
            for transpose in [false, true] {
                for (s, mat, which) in [(&first, &a, "first"), (&second, &m, "second")] {
                    let mut x = b.clone();
                    solve(s, &mut x, transpose)
                        .unwrap_or_else(|why| panic!("{label} {name} {which}: {why}"));
                    let reference = alone(mat, transpose);
                    assert!(
                        x.iter().zip(&reference).all(|(p, q)| p.to_bits() == q.to_bits()),
                        "{label} {name} {which} transpose={transpose}: not the answer of a solver alone"
                    );
                }
            }
        }
    }
}

/// A factorization forgets the values it held before. After a singular matrix (the block
/// falls back to pivoting) or one whose f32 factors are too weak (mixed precision goes to
/// f64), a refactorization gives the answers of a new factorization, to the bit.
#[test]
fn a_refactorization_remembers_nothing_of_the_values_before() {
    let weak = weak_block(300, 0);
    let n = weak.n();
    let with_diagonal = |diagonal: f64| {
        let mut a = weak.clone();
        let (colptr, rowidx) = (a.colptr().to_vec(), a.rowidx().to_vec());
        for j in 0..n {
            let p = (colptr[j]..colptr[j + 1]).find(|&p| rowidx[p] == j).unwrap();
            a.values_mut()[p] = diagonal;
        }
        a
    };
    let sound = with_diagonal(10.0);
    let mut singular = sound.clone();
    singular.values_mut().fill(0.0);
    let multifrontal = |s: &Factorization| s.info().contains("mf(");
    let answers = |s: &Factorization| -> Vec<u64> {
        let mut bits = Vec::new();
        for (transpose, columns) in [(false, 1), (true, 1), (false, 8), (true, 8)] {
            let mut b: Vec<f64> = (0..n * columns).map(|i| ((i * 7) % 5) as f64).collect();
            solve(s, &mut b, transpose).unwrap();
            bits.extend(b.iter().map(|v| v.to_bits()));
        }
        bits
    };
    for name in ["fastlca-f64", "fastlca-mixed", "fastlca-f32"] {
        let sym = Symbolic::new(&sound, &opts(name)).unwrap();
        let new = answers(&sym.factor(&sound).unwrap());
        let mut lu = sym.factor(&sound).unwrap();
        assert!(multifrontal(&lu), "{name}: the block is large enough for a multifrontal one");

        assert!(matches!(lu.refactor(&singular), Err(Error::Singular(_))), "{name}");
        assert!(!multifrontal(&lu), "{name}: fell back");
        lu.refactor(&sound).unwrap();
        assert!(multifrontal(&lu), "{name}: the fallback lasted");
        assert!(answers(&lu) == new, "{name}: other bits after a singular matrix");

        lu.refactor(&weak).unwrap();
        // (what the f32 factors alone give for it is not checked)
        let _ = lu.solve(&mut vec![1.0; n]);
        lu.refactor(&sound).unwrap();
        assert!(answers(&lu) == new, "{name}: other bits after a matrix f32 is too weak for");
    }
}

/// A hit of the cache is the kept analysis (a pointer) with the options of the caller,
/// whatever options it was first made with. Only what shapes the analysis keeps two sets
/// of options apart: `Precision::F32` does not align rows.
#[test]
fn a_cache_hit_takes_the_options_of_the_caller() {
    let w = weak_block(300, 0);
    let xt: Vec<f64> = (0..w.n()).map(|i| 1.0 + (i % 3) as f64).collect();
    let mut rhs = vec![0f64; w.n()];
    w.matvec(&xt, &mut rhs);
    let cache = Cache::new();
    let error_of = |o: &Options| {
        let (sym, hit) = cache.analyze(&w, o).unwrap();
        assert_eq!(sym.options(), o);
        let mut x = rhs.clone();
        sym.factor(&w).unwrap().solve(&mut x).unwrap();
        (rel_diff(&x, &xt), hit, sym)
    };
    let (checked, hit, first) = error_of(&opts("fastlca-f64"));
    assert!(checked < 1e-8 && !hit);
    // the check off, other threads, mixed precision, a tight tolerance: the same analysis
    let (unchecked, hit, sym) = error_of(&opts("fastlca-f64-nocheck"));
    assert!(
        unchecked > 1e-3 && hit && sym.ptr_eq(&first),
        "the check is off for this caller: {unchecked:e}"
    );
    for o in [
        opts("fastlca-f64"),
        opts("fastlca-f64").threads(3),
        opts("fastlca-mixed"),
        opts("fastlca-f64").check_tolerance(Options::TIGHT_TOLERANCE),
    ] {
        let (e, hit, sym) = error_of(&o);
        assert!(e < 1e-8 && hit && sym.ptr_eq(&first), "{o:?}: {e:e}");
    }
    // f32 factors alone: another analysis, kept next to the first
    let (_, hit, pre) = error_of(&opts("fastlca-f32"));
    assert!(!hit && !pre.ptr_eq(&first));
    assert!(
        first.with_options(Options::new(Precision::F32)).is_none()
            && pre.with_options(opts("fastlca-f64")).is_none()
    );
    assert!(error_of(&opts("fastlca-f32")).1 && error_of(&opts("fastlca-f64")).1);
    // another pattern is another analysis
    let (other, hit) = cache.analyze(&weak_block(40, 0), &opts("fastlca-f64")).unwrap();
    assert!(!hit && !other.ptr_eq(&first));
    // and an emptied cache starts again
    cache.clear();
    assert!(!error_of(&opts("fastlca-f64")).1);
}

/// Four threads that each refactorize and solve with their own factorization of one
/// `Symbolic` get, to the bit, what each gets when it runs alone. Nothing a factorization
/// learns or allocates is shared through the analysis. Rows in the order of the columns
/// and in another order, f64 and mixed.
#[test]
fn threads_with_their_own_factorizations_get_the_bits_of_one_alone() {
    let plain = eco(3000, 73);
    for (label, a) in
        [("plain", plain.clone()), ("rows in another order", permuted_rows(&plain, 11))]
    {
        let n = a.n();
        for name in ["fastlca-f64", "fastlca-mixed"] {
            let sym = Symbolic::new(&a, &opts(name)).unwrap();
            // draw d of thread t: every value moved by up to 0.1%
            let values = |t: usize, d: usize| -> Vec<f64> {
                a.values()
                    .iter()
                    .enumerate()
                    .map(|(p, v)| {
                        v * (1.0 + 1e-3 * (((p * 31 + t * 7 + d * 13) % 97) as f64 / 97.0))
                    })
                    .collect()
            };
            let run = |t: usize| -> Vec<u64> {
                let mut lu = sym.factor(&a).unwrap();
                let mut bits = Vec::new();
                for d in 0..6 {
                    lu.refactor_values(&values(t, d)).unwrap();
                    for transpose in [false, true] {
                        let mut b = vec![0.0; n * 3];
                        for c in 0..3 {
                            b[c * n + (t * 131 + d * 17 + c * 501) % n] = 1.0;
                        }
                        solve(&lu, &mut b, transpose).unwrap();
                        bits.extend(b.iter().map(|v| v.to_bits()));
                    }
                }
                bits
            };
            let alone: Vec<Vec<u64>> = (0..4).map(run).collect();
            assert!(alone[0] != alone[1], "{label} {name}: the threads have different work");
            for round in 0..3 {
                let together: Vec<Vec<u64>> = std::thread::scope(|sc| {
                    let handles: Vec<_> = (0..4).map(|t| sc.spawn(move || run(t))).collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                for t in 0..4 {
                    assert!(
                        together[t] == alone[t],
                        "{label} {name}, round {round}: thread {t} got other bits than alone"
                    );
                }
            }
        }
    }
}
