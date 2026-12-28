//! `Cache::solve_once`: GMRES the first time a matrix is seen, LU the second time,
//! the kept factors after that; always backward stable.
mod common;

use common::{opts, rows_swapped};
use fastlca_solver::{Cache, CacheConfig, Csc, Gmres, SolvedBy};
use fastlca_test_matrices as test_matrices;

fn berr(a: &Csc, x: &[f64], b: &[f64], t: bool) -> f64 {
    let mut r = vec![0f64; a.n()];
    if t {
        a.matvec_transposed(x, &mut r)
    } else {
        a.matvec(x, &mut r)
    }
    let rn = r.iter().zip(b).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
    let xn = x.iter().fold(0f64, |s, v| s.max(v.abs()));
    let an = if t { test_matrices::norm_inf(&a.transpose()) } else { test_matrices::norm_inf(a) };
    rn / (an * xn + b.iter().fold(0f64, |s, v| s.max(v.abs())))
}

#[test]
fn gmres_then_factor_then_cached() {
    let cache = Cache::new();
    for (k, a) in [
        test_matrices::eco(3000, 51, &test_matrices::EcoParams::default()),
        test_matrices::dense(400, 0.05, 52),
    ]
    .into_iter()
    .enumerate()
    {
        for t in [false, true] {
            let b: Vec<f64> = (0..a.n()).map(|i| ((i * 7 + k) % 13) as f64 - 6.0).collect();
            let mut got = vec![];
            let mut xs = vec![];
            for _ in 0..3 {
                let mut x = b.clone();
                got.push(cache.solve_once(&a, &mut x, &opts("fastlca-mixed"), t).unwrap());
                let e = berr(&a, &x, &b, t);
                assert!(e < 1e-14, "matrix {k} t={t} {:?}: backward error {e:e}", got.last());
                xs.push(x);
            }
            // a transpose solve on the same matrix may find it already factorized
            assert!(got[1] != SolvedBy::Gmres && got[2] == SolvedBy::KeptFactors, "{got:?}");
            let d = xs[0].iter().zip(&xs[1]).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
            let xn = xs[1].iter().fold(0f64, |s, v| s.max(v.abs()));
            assert!(d <= 1e-9 * xn, "GMRES and LU answers differ by {d:e} (|x| {xn:e})");
        }
    }
}

#[test]
fn zero_diagonal_falls_back_to_lu() {
    // a permutation-like matrix with zero diagonal: Jacobi is undefined
    let n = 50;
    let t: Vec<(usize, usize, f64)> = (0..n).map(|j| ((j + 1) % n, j, 2.0 + j as f64)).collect();
    let a = Csc::from_triplets(n, t);
    let b: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mut x = b.clone();
    let via = Cache::new().solve_once(&a, &mut x, &opts("fastlca-f64"), false).unwrap();
    assert_eq!(via, SolvedBy::NewFactorization);
    assert!(berr(&a, &x, &b, false) < 1e-14);
}

#[test]
fn reused_plan_and_warm_start_across_draws() {
    // Monte Carlo pattern: same structure, new values, same demand
    let a = test_matrices::eco(3000, 61, &test_matrices::EcoParams::default());
    let b: Vec<f64> = (0..a.n()).map(|i| if i == a.n() / 3 { 1.0 } else { 0.0 }).collect();
    let cache = Cache::new();
    for d in 0..10u64 {
        // a solve of the same matrix in the other orientation would factorize it
        let t = d % 2 == 1;
        let mut m = a.clone();
        for (k, v) in m.values_mut().iter_mut().enumerate() {
            *v *= 1.0 + 0.05 * (((k as u64 * 2654435761 + d * 97) % 1000) as f64 / 500.0 - 1.0);
        }
        {
            let mut x = b.clone();
            let via = cache.solve_once(&m, &mut x, &opts("fastlca-f64"), t).unwrap();
            assert_eq!(via, SolvedBy::Gmres, "draw {d} t={t}");
            let e = berr(&m, &x, &b, t);
            assert!(e < 1e-14, "draw {d} t={t}: backward error {e:e}");
        }
    }
}

/// When GMRES declines, the matrix is factorized, also when the factors of another matrix
/// with the same pattern are kept (an earlier draw): they are no preconditioner for it.
/// The new factors replace the kept ones and answer the next call for the same matrix.
#[test]
fn a_declined_matrix_is_factorized_though_factors_of_its_pattern_are_kept() {
    let a = rows_swapped(&test_matrices::eco(2000, 71, &test_matrices::EcoParams::default()));
    let b: Vec<f64> = (0..a.n()).map(|i| if i == 7 { 1.0 } else { 0.0 }).collect();
    let cache = Cache::new();
    let mut vias = Vec::new();
    let mut draws = vec![a.clone()];
    for d in 1..4u64 {
        let mut m = a.clone();
        for (k, v) in m.values_mut().iter_mut().enumerate() {
            *v *= 1.0 + 0.01 * (((k as u64 * 40503 + d * 13) % 1000) as f64 / 500.0 - 1.0);
        }
        draws.push(m);
    }
    for (d, m) in draws.iter().enumerate() {
        for _ in 0..2 {
            let mut x = b.clone();
            vias.push(cache.solve_once(m, &mut x, &opts("fastlca-f64"), false).unwrap());
            assert!(berr(m, &x, &b, false) < 1e-14, "draw {d}");
        }
    }
    use SolvedBy::{KeptFactors as Kept, NewFactorization as New};
    assert_eq!(vias, [New, Kept, New, Kept, New, Kept, New, Kept]);
}

/// Kept factors of the pattern do not divert a draw GMRES can answer: with the factors of
/// draw 0 kept, the next draws are answered by GMRES, not by the factors and not by a new
/// factorization.
#[test]
fn kept_factors_of_the_pattern_leave_a_draw_to_gmres() {
    let a = test_matrices::eco(3000, 61, &test_matrices::EcoParams::default());
    let b: Vec<f64> = (0..a.n()).map(|i| if i == a.n() / 3 { 1.0 } else { 0.0 }).collect();
    let cache = Cache::new();
    // draw 0 is solved twice, so it is factorized and kept
    let mut x = b.clone();
    assert_eq!(cache.solve_once(&a, &mut x, &opts("fastlca-f64"), false).unwrap(), SolvedBy::Gmres);
    let mut x = b.clone();
    assert_eq!(
        cache.solve_once(&a, &mut x, &opts("fastlca-f64"), false).unwrap(),
        SolvedBy::NewFactorization
    );
    for d in 1..4u64 {
        let mut m = a.clone();
        for (k, v) in m.values_mut().iter_mut().enumerate() {
            *v *= 1.0 + 0.05 * (((k as u64 * 2654435761 + d * 97) % 1000) as f64 / 500.0 - 1.0);
        }
        let mut x = b.clone();
        assert_eq!(
            cache.solve_once(&m, &mut x, &opts("fastlca-f64"), false).unwrap(),
            SolvedBy::Gmres,
            "draw {d}"
        );
        assert!(berr(&m, &x, &b, false) < 1e-14, "draw {d}");
    }
    // the factors of draw 0 are still the kept ones
    let mut x = b.clone();
    assert_eq!(
        cache.solve_once(&a, &mut x, &opts("fastlca-f64"), false).unwrap(),
        SolvedBy::KeptFactors
    );
}

/// A tolerance that is not a number, or is negative, counts as the default (the docs of
/// `Options::check_tolerance`). The kept factors must count it the same way: a caller that
/// passes NaN gets them on the third call like any other, and shares them with a caller
/// that passes the default or another value that counts as it.
#[test]
fn a_tolerance_that_counts_as_the_default_shares_the_kept_factors() {
    let a = test_matrices::eco(2000, 5, &test_matrices::EcoParams::default());
    let once = |cache: &Cache, tol: Option<f64>| {
        let mut b = vec![0.0; a.n()];
        b[3] = 1.0;
        cache
            .solve_once(
                &a,
                &mut b,
                &tol.map_or(opts("fastlca-f64"), |t| opts("fastlca-f64").check_tolerance(t)),
                false,
            )
            .unwrap()
    };
    for tol in [None, Some(f64::NAN), Some(-1.0), Some(f64::INFINITY)] {
        let cache = Cache::new();
        let vias: Vec<SolvedBy> = (0..5).map(|_| once(&cache, tol)).collect();
        assert_eq!(
            vias,
            [
                SolvedBy::Gmres,
                SolvedBy::NewFactorization,
                SolvedBy::KeptFactors,
                SolvedBy::KeptFactors,
                SolvedBy::KeptFactors
            ],
            "tolerance {tol:?}"
        );
        // the factors kept for this caller serve the others, and not one with another tolerance
        for other in [None, Some(f64::NAN), Some(-1.0), Some(1e-10)] {
            assert_eq!(
                once(&cache, other),
                SolvedBy::KeptFactors,
                "kept with {tol:?}, asked with {other:?}"
            );
        }
        assert_eq!(
            once(&cache, Some(1e-15)),
            SolvedBy::NewFactorization,
            "kept with {tol:?}, asked with the tight tolerance"
        );
    }
}

/// Five solves of one matrix through a cache with `config`: how each was answered. Every
/// answer must solve the system, whichever way it was reached.
fn five(config: CacheConfig, a: &Csc) -> Vec<SolvedBy> {
    let cache = Cache::with_config(config);
    let b: Vec<f64> = (0..a.n()).map(|i| (i % 13) as f64 - 6.0).collect();
    (0..5)
        .map(|k| {
            let mut x = b.clone();
            let via = cache.solve_once(a, &mut x, &opts("fastlca-f64"), false).unwrap();
            let e = berr(a, &x, &b, false);
            assert!(e < 1e-14, "{config:?}, call {k}, {via:?}: backward error {e:e}");
            via
        })
        .collect()
}

/// A right-hand side of zeros has the solution zero, with no solve: the call says so,
/// and leaves nothing behind that the next call of the same matrix would use.
#[test]
fn a_zero_right_hand_side_is_answered_without_a_solve() {
    let a = test_matrices::eco(3000, 51, &test_matrices::EcoParams::default());
    let cache = Cache::new();
    for t in [false, true] {
        let mut x = vec![0.0; a.n()];
        assert_eq!(
            cache.solve_once(&a, &mut x, &opts("fastlca-f64"), t).unwrap(),
            SolvedBy::ZeroRhs
        );
        assert!(x.iter().all(|&v| v == 0.0));
    }
    // the matrix comes for the first time: GMRES, as without the calls above
    let mut x = vec![1.0; a.n()];
    assert_eq!(cache.solve_once(&a, &mut x, &opts("fastlca-f64"), false).unwrap(), SolvedBy::Gmres);
    // with its factors kept, zeros are still not a solve with them
    cache.solve_once(&a, &mut vec![1.0; a.n()], &opts("fastlca-f64"), false).unwrap();
    assert_eq!(
        cache.solve_once(&a, &mut vec![0.0; a.n()], &opts("fastlca-f64"), false).unwrap(),
        SolvedBy::ZeroRhs
    );
}

/// Processes 0 and 1 buy from each other (a loop); process 2 buys from 3, and neither is
/// tied to the loop; 4 buys from the loop.
fn loop_and_a_chain_apart() -> Csc {
    let t = vec![
        (0, 0, 1.0),
        (1, 0, -0.5),
        (0, 1, -0.5),
        (1, 1, 1.0),
        (2, 2, 2.0),
        (3, 2, -0.5),
        (3, 3, 1.0),
        (0, 4, -0.3),
        (4, 4, 1.0),
    ];
    Csc::from_triplets(5, t)
}

/// A demand that reaches no loop is answered by substitution in supply-chain order, with
/// no iteration: the route says `Substitution` and the answer is exact. A demand on the
/// loop is answered by GMRES.
#[test]
fn a_demand_that_reaches_no_loop_is_answered_by_substitution() {
    let a = loop_and_a_chain_apart();
    for (t, want) in [(false, [0.0, 0.0, 0.5, 0.25, 0.0]), (true, [0.0, 0.0, 0.5, 0.0, 0.0])] {
        let mut x = vec![0.0, 0.0, 1.0, 0.0, 0.0];
        assert_eq!(
            Cache::new().solve_once(&a, &mut x, &opts("fastlca-f64"), t).unwrap(),
            SolvedBy::Substitution,
            "t={t}"
        );
        assert_eq!(x, want, "t={t}");
        let b = vec![1.0, 0.0, 0.0, 0.0, 0.0];
        let mut x = b.clone();
        assert_eq!(
            Cache::new().solve_once(&a, &mut x, &opts("fastlca-f64"), t).unwrap(),
            SolvedBy::Gmres,
            "t={t}"
        );
        assert!(berr(&a, &x, &b, t) < 1e-14, "t={t}");
    }
}

/// The settings of the one-shot solve are a value of each cache: two caches with two
/// configurations answer the same calls in two ways, in one process.
#[test]
fn each_cache_follows_its_own_configuration() {
    use SolvedBy::{KeptFactors as Kept, NewFactorization as New};
    let a = test_matrices::eco(3000, 51, &test_matrices::EcoParams::default());
    let new = CacheConfig::new;
    assert_eq!(five(new(), &a), [SolvedBy::Gmres, New, Kept, Kept, Kept], "the default");
    assert_eq!(five(new().gmres(Gmres::Off), &a), [New, Kept, Kept, Kept, Kept], "without GMRES");
    assert_eq!(
        five(new().keep_factors(false), &a),
        [SolvedBy::Gmres, New, New, New, New],
        "no factors kept"
    );
    let nothing = new().gmres(Gmres::Off).max_analyses(0).keep_factors(false);
    assert_eq!(five(nothing, &a), [New; 5], "nothing kept, no GMRES");
    // a cache in a static is built from a configuration too
    static PLAIN: Cache = Cache::with_config(CacheConfig::new().gmres(Gmres::Off));
    let mut x = vec![1.0; a.n()];
    assert_eq!(PLAIN.solve_once(&a, &mut x, &opts("fastlca-f64"), false).unwrap(), New);
}

/// `Gmres::Jacobi` is the diagonal preconditioner on every loop. On a loop of 1,000
/// processes, each buying 0.999 of a unit from the next, the automatic choice,
/// Gauss-Seidel in supply-chain order, is almost exact; the diagonal moves the demand one
/// process per iteration and runs out of budget, so the first call factorizes.
#[test]
fn the_jacobi_setting_replaces_the_automatic_preconditioner() {
    let n = 1000;
    let a = Csc::from_triplets(
        n,
        (0..n).flat_map(|i| [(i, i, 1.0), ((i + 1) % n, i, -0.999)]).collect(),
    );
    assert_eq!(five(CacheConfig::new(), &a)[0], SolvedBy::Gmres);
    assert_eq!(five(CacheConfig::new().gmres(Gmres::Jacobi), &a)[0], SolvedBy::NewFactorization);
}

/// `Gmres::Jacobi` holds for cycles other than the largest too: a ring of 200 processes,
/// each buying 0.9999 of a unit from the next, which buys from a ring of 1,500 (with 300
/// processes buying from that one), is solved in Aᵀ by GMRES under the automatic choice,
/// while the diagonal needs as many products as the ring has processes, more than its
/// budget of 150: it declines, and the first call factorizes, with the factorization's
/// answer.
#[test]
fn the_jacobi_setting_holds_for_small_cycles() {
    let ring = 200;
    let mut t = Vec::new();
    for i in 0..1500 {
        t.extend([(i, i, 1.0), ((i + 1) % 1500, i, -0.5)]);
    }
    for k in 0..ring {
        t.extend([(1500 + k, 1500 + k, 1.0), (1500 + (k + 1) % ring, 1500 + k, -0.9999)]);
    }
    t.push((3, 1500, -0.01));
    let n = 1500 + ring + 300;
    for k in 1500 + ring..n {
        t.extend([(k, k, 1.0), (k % 1500, k, -0.1)]);
    }
    let a = Csc::from_triplets(n, t);
    let b = vec![1.0; n];
    for (config, via) in [
        (CacheConfig::new(), SolvedBy::Gmres),
        (CacheConfig::new().gmres(Gmres::Jacobi), SolvedBy::NewFactorization),
    ] {
        let mut x = b.clone();
        assert_eq!(
            Cache::with_config(config).solve_once(&a, &mut x, &opts("fastlca-f64"), true).unwrap(),
            via,
            "{config:?}"
        );
        let mut r = vec![0.0; n];
        let e = a.componentwise_backward_error(&x, &b, &mut r, true);
        assert!(e <= 1e-12, "{config:?}: backward error {e:e}");
    }
}

/// A long supply chain without loops (each process takes 1.2 units of the one before) is
/// answered by substitution alone, with or without `Gmres::Jacobi`: no GMRES runs, and the
/// answer is accurate on the whole matrix, in both orientations.
#[test]
fn an_acyclic_matrix_is_answered_by_substitution() {
    let n = 2000;
    let mut chain: Vec<(usize, usize, f64)> = (0..n).map(|j| (j, j, 1.0)).collect();
    chain.extend((1..n).map(|i| (i, i - 1, -1.2)));
    let a = Csc::from_triplets(n, chain);
    let b: Vec<f64> = (0..n).map(|i| (i % 13) as f64 - 6.0).collect();
    for config in [CacheConfig::new(), CacheConfig::new().gmres(Gmres::Jacobi)] {
        for t in [false, true] {
            let mut x = b.clone();
            assert_eq!(
                Cache::with_config(config).solve_once(&a, &mut x, &opts("fastlca-f64"), t).unwrap(),
                SolvedBy::Substitution,
                "{config:?} t={t}"
            );
            let mut r = vec![0.0; n];
            let e = a.componentwise_backward_error(&x, &b, &mut r, t);
            assert!(e <= 1e-12, "{config:?} t={t}: backward error {e:e}");
        }
    }
}

/// `max_analyses` is how many analyses a cache keeps: none, one, or the default four.
#[test]
fn a_cache_keeps_as_many_analyses_as_its_configuration_says() {
    let o = opts("fastlca-f64");
    let (a, b) = (
        test_matrices::eco(800, 1, &test_matrices::EcoParams::default()),
        test_matrices::eco(900, 2, &test_matrices::EcoParams::default()),
    );
    let hits = |cache: &Cache| [&a, &a, &b, &a].map(|m| cache.analyze(m, &o).unwrap().1);
    assert_eq!(hits(&Cache::new()), [false, true, false, true], "four kept: both patterns stay");
    assert_eq!(
        hits(&Cache::with_config(CacheConfig::new().max_analyses(1))),
        [false, true, false, false],
        "one kept: the second pattern replaces the first"
    );
    assert_eq!(
        hits(&Cache::with_config(CacheConfig::new().max_analyses(0))),
        [false; 4],
        "none kept"
    );
}

/// A ring of 200 processes (each buys 0.5 of a unit from the next), a cycle of 3 processes
/// that buys from it, whose columns of Z sum to `1 - delta`, and 50 processes outside.
fn ring_and_cycle(delta: f64) -> Csc {
    let mut t = Vec::new();
    for i in 0..200 {
        t.push((i, i, 1.0));
        t.push(((i + 1) % 200, i, -0.5));
    }
    for k in 0..3 {
        let j = 200 + k;
        t.push((j, j, 1.0));
        t.push((200 + (k + 1) % 3, j, -(1.0 - delta)));
        t.push((k * 7, j, -0.1));
    }
    for k in 0..50 {
        t.push((203 + k, 203 + k, 1.0));
        t.push((k % 200, 203 + k, -0.2));
    }
    Csc::from_triplets(253, t)
}

/// What a small cycle that is singular gives (the doc of `solve_once`): exactly singular,
/// the error of the factorization, `b` all NaN; singular to rounding (1e-15 from it),
/// GMRES on the cycle declines and the factorization answers with an x as large as the
/// inverse of that distance, a solution in the componentwise sense. A cycle 0.1 from
/// singular is solved by GMRES.
#[test]
fn a_singular_small_cycle_is_left_to_the_factorization() {
    for t in [false, true] {
        let b = vec![1.0; 253];
        let mut x = b.clone();
        let got = Cache::new().solve_once(&ring_and_cycle(0.0), &mut x, &opts("fastlca-f64"), t);
        assert!(
            matches!(got, Err(fastlca_solver::Error::Singular(_))) && x.iter().all(|v| v.is_nan()),
            "t={t}: {got:?}"
        );
        for (delta, via, size) in
            [(1e-15, SolvedBy::NewFactorization, 1e14), (0.1, SolvedBy::Gmres, 1.0)]
        {
            let a = ring_and_cycle(delta);
            let mut x = b.clone();
            assert_eq!(
                Cache::new().solve_once(&a, &mut x, &opts("fastlca-f64"), t).unwrap(),
                via,
                "delta {delta} t={t}"
            );
            let mut r = vec![0.0; 253];
            let e = a.componentwise_backward_error(&x, &b, &mut r, t);
            let largest = x.iter().fold(0f64, |s, v| s.max(v.abs()));
            assert!(
                e <= 1e-12 && largest >= size && largest < 1e3 * size.max(10.0),
                "delta {delta} t={t}: backward error {e:e}, largest {largest:e}"
            );
        }
    }
}
