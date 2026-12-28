//! When the one-shot GMRES stops: a residual that sits on a plateau for fewer products
//! than the stagnation window is not a reason to decline, and a loop on which GMRES
//! cannot converge is handed to the factorization after about that many products. What
//! it accepts is as close to the answer as what the factorization returns, also on a
//! loop whose units span many decades, and what it cannot reach goes to the
//! factorization.

mod common;

use fastlca_solver::iterative::{GmresPlan, Preconditioner};
use fastlca_solver::{Cache, CacheConfig, Csc, Gmres, Options, Precision, SolvedBy, Symbolic};

/// The products a cycle may spend without halving its residual before GMRES hands the loop
/// to the factorization (the cost bound of `GmresPlan::solve`).
const STAGNATION_WINDOW: usize = 32;

/// The parameters of the one-shot GMRES of `Cache::solve_once`.
fn solve_as_the_cache_does(
    plan: &mut GmresPlan,
    a: &Csc,
    b: &[f64],
) -> (fastlca_solver::iterative::GmresStats, Vec<f64>) {
    let mut x = vec![0.0; a.n()];
    let restart = (2_000_000 / a.n()).clamp(20, 120);
    let stats = plan.solve(a, b, &mut x, 1e-15, restart, 150).unwrap();
    (stats, x)
}

/// The factorization's answer to op(A) x = b.
fn factorized_answer(a: &Csc, b: &[f64], transpose: bool) -> Vec<f64> {
    let lu = Symbolic::new(a, &Options::new(Precision::F64)).unwrap().factor(a).unwrap();
    let mut x = b.to_vec();
    common::solve(&lu, &mut x, transpose).unwrap();
    x
}

/// The answer to op(A) x = b of a factorization whose check refines every solve to
/// rounding level (`Options::TIGHT_TOLERANCE`): the reference.
fn reference_answer(a: &Csc, b: &[f64], transpose: bool) -> Vec<f64> {
    let options = Options::new(Precision::F64).check_tolerance(Options::TIGHT_TOLERANCE);
    let lu = Symbolic::new(a, &options).unwrap().factor(a).unwrap();
    let mut x = b.to_vec();
    common::solve(&lu, &mut x, transpose).unwrap();
    x
}

fn largest_relative_difference(x: &[f64], y: &[f64]) -> f64 {
    x.iter()
        .zip(y)
        .map(|(p, q)| (p - q).abs() / p.abs().max(q.abs()).max(f64::MIN_POSITIVE))
        .fold(0.0, f64::max)
}

/// The largest |difference| between x and the reference, over the largest |reference|.
fn normwise_distance(x: &[f64], reference: &[f64]) -> f64 {
    let largest = |v: &mut dyn Iterator<Item = f64>| v.fold(0f64, f64::max);
    largest(&mut x.iter().zip(reference).map(|(p, q)| (p - q).abs()))
        / largest(&mut reference.iter().map(|v| v.abs()))
}

fn unit_demand(n: usize, row: usize) -> Vec<f64> {
    let mut b = vec![0.0; n];
    b[row] = 1.0;
    b
}

/// One loop of `rows` processes whose products are measured in units spread over
/// `decades` decades: A = D (I − Z) D⁻¹. Z has 3 entries per column, the next process (a
/// ring, so the loop is strongly connected) and two drawn at random, which sum to
/// `column_sum` in a common unit; D holds 10^u, with u spread evenly over `decades` and
/// shuffled. The answer spans about as many decades as the units: a residual small
/// against its norm can be large against the terms of a row whose x is small.
fn wide_range_loop(rows: usize, column_sum: f64, decades: f64, seed: u64) -> Csc {
    let mut state = seed | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut exponent: Vec<f64> =
        (0..rows).map(|i| decades * i as f64 / (rows - 1) as f64).collect();
    for i in (1..rows).rev() {
        exponent.swap(i, (next() % (i as u64 + 1)) as usize);
    }
    let mut t = Vec::new();
    for j in 0..rows {
        let mut bought = vec![(j + 1) % rows];
        for _ in 1..3 {
            let i = (next() % rows as u64) as usize;
            if i != j && !bought.contains(&i) {
                bought.push(i);
            }
        }
        let weights: Vec<f64> =
            bought.iter().map(|_| 0.05 + (next() % 1_000_000) as f64 / 1e6).collect();
        let sum: f64 = weights.iter().sum();
        t.push((j, j, 1.0));
        for (&i, w) in bought.iter().zip(&weights) {
            t.push((i, j, -column_sum * w / sum * 10f64.powf(exponent[i] - exponent[j])));
        }
    }
    Csc::from_triplets(rows, t)
}

/// A ring of `ring` processes (rows 0 to ring − 1), each buying `weight` of a unit from
/// the next, and a supply chain of 50 processes after it (row ring + k buys 0.9 of a unit
/// from row ring + k + 1), whose first process sells to the ring's first. In Aᵀ x = b a
/// demand on the last process of the chain reaches the ring through one row: the ring's
/// right-hand side is a unit vector there, and with the diagonal as the preconditioner
/// the residual of GMRES falls only as 1/√k until the Krylov space holds the whole ring,
/// at `ring` products.
fn chain_into_a_ring(ring: usize, weight: f64) -> (Csc, Vec<f64>) {
    let chain = 50;
    let n = ring + chain;
    let mut t: Vec<(usize, usize, f64)> = (0..n).map(|i| (i, i, 1.0)).collect();
    t.extend((0..ring).map(|i| ((i + 1) % ring, i, -weight)));
    t.extend((ring..n - 1).map(|j| (j + 1, j, -0.9)));
    t.push((ring, 0, -0.5));
    let mut b = vec![0.0; n];
    b[n - 1] = 1.0;
    (Csc::from_triplets(n, t), b)
}

/// A residual that falls only as 1/√k for 20 products (from product k it halves at
/// product 4k), then reaches the answer: GMRES with the diagonal converges, the stagnation
/// window being longer than any stretch without a halving, and `solve_once` with the
/// diagonal answers by GMRES, as the factorization does. (A rule that asked for a halving
/// every four products would decline it after 9.)
#[test]
fn a_residual_that_sits_on_a_plateau_from_the_start_converges() {
    let (a, b) = chain_into_a_ring(20, 0.999);
    let mut plan = GmresPlan::new(&a, true, Preconditioner::Jacobi).unwrap();
    let (stats, x) = solve_as_the_cache_does(&mut plan, &a, &b);
    assert!(stats.converged && stats.loops == 1 && stats.matvecs <= 25, "{stats:?}");
    let want = factorized_answer(&a, &b, true);
    assert!(largest_relative_difference(&x, &want) <= 1e-12);

    let mut y = b.clone();
    let via = Cache::with_config(CacheConfig::new().gmres(Gmres::Jacobi))
        .solve_once(&a, &mut y, &Options::new(Precision::F64), true)
        .unwrap();
    assert_eq!(via, SolvedBy::Gmres);
    assert!(largest_relative_difference(&y, &want) <= 1e-12);
}

/// A dense table whose off-diagonal entries are ten times those of a productive one: its
/// residual does not halve, and GMRES declines after the stagnation window, well before
/// its budget of 150 products.
#[test]
fn a_loop_gmres_cannot_solve_is_declined_after_the_stagnation_window() {
    let mut a = fastlca_test_matrices::dense(400, 0.3, 5);
    let (colptr, rowidx) = (a.colptr().to_vec(), a.rowidx().to_vec());
    for j in 0..a.n() {
        for p in colptr[j]..colptr[j + 1] {
            if rowidx[p] != j {
                a.values_mut()[p] *= 10.0;
            }
        }
    }
    let b = vec![1.0; a.n()];
    for transpose in [false, true] {
        let mut plan = GmresPlan::new(&a, transpose, Preconditioner::Auto).unwrap();
        let (stats, _) = solve_as_the_cache_does(&mut plan, &a, &b);
        assert!(
            !stats.converged && stats.matvecs <= STAGNATION_WINDOW + 2,
            "t={transpose}: {stats:?}"
        );
    }
}

/// A loop of 60 processes whose units span 8 decades, all ones, Aᵀ: GMRES answers it, and
/// its answer is as close to the reference as a factorization's. (An acceptance test
/// whose denominator has a floor relative to the largest |x| measures the residual of the
/// rows of small x against that floor, and accepts an answer that is not that close.)
#[test]
fn a_gmres_answer_is_as_close_as_the_factorization() {
    let a = wide_range_loop(60, 0.99, 8.0, 1);
    let b = vec![1.0; a.n()];
    let want = reference_answer(&a, &b, true);
    let mut x = b.clone();
    let via = Cache::new().solve_once(&a, &mut x, &Options::default(), true).unwrap();
    assert_eq!(via, SolvedBy::Gmres);
    let distance = normwise_distance(&x, &want);
    assert!(distance <= 1e-12, "{distance:.2e}");
}

/// The same kind of loop with units over 26 decades and a unit demand: whichever path
/// answers, the answer is as close to the reference as a factorization's.
#[test]
fn an_answer_on_units_over_26_decades_is_as_close_as_the_factorization() {
    let a = wide_range_loop(60, 0.99, 26.0, 1);
    let b = unit_demand(a.n(), 15);
    for transpose in [false, true] {
        let want = reference_answer(&a, &b, transpose);
        let mut x = b.clone();
        let via = Cache::new().solve_once(&a, &mut x, &Options::default(), transpose).unwrap();
        let distance = normwise_distance(&x, &want);
        assert!(distance <= 1e-12, "transposed {transpose}, {via:?}: {distance:.2e}");
    }
}

/// A ring of 60 processes, each buying half a unit from the one before it, and a demand
/// on process 0, with the diagonal as the preconditioner: GMRES reaches one more process
/// per product, and the answer halves from each process to the next (x_i = 2⁻ⁱ / (1 −
/// 2⁻⁶⁰)). Every iterate has a row at the edge of the part reached whose error is 1 (its
/// x is still zero, and its residual is all of its terms), so the error does not halve
/// over 32 products and GMRES declines, though it would converge after about 60. That is
/// the price of measuring every row against its own terms: one factorization, whose
/// answer is exact to rounding. The decline reports the error it reached.
#[test]
fn a_demand_that_reaches_a_loop_late_goes_to_the_factorization() {
    let n = 60;
    let mut t: Vec<(usize, usize, f64)> = (0..n).map(|i| (i, i, 1.0)).collect();
    t.extend((0..n).map(|i| ((i + 1) % n, i, -0.5)));
    let a = Csc::from_triplets(n, t);
    let b = unit_demand(n, 0);

    let mut plan = GmresPlan::new(&a, false, Preconditioner::Jacobi).unwrap();
    let (stats, _) = solve_as_the_cache_does(&mut plan, &a, &b);
    assert!(
        !stats.converged && stats.backward_error.is_finite() && stats.backward_error > 1e-13,
        "{stats:?}"
    );

    let mut x = b.clone();
    let via = Cache::with_config(CacheConfig::new().gmres(Gmres::Jacobi))
        .solve_once(&a, &mut x, &Options::default(), false)
        .unwrap();
    assert_eq!(via, SolvedBy::NewFactorization);
    let exact: Vec<f64> =
        (0..n).map(|i| 0.5f64.powi(i as i32) / (1.0 - 0.5f64.powi(n as i32))).collect();
    let difference = largest_relative_difference(&x, &exact);
    assert!(difference <= 1e-15, "{difference:.2e}");
}

/// The public function and the factorization's check compute the same error, every row
/// against its own terms, so an answer the check returns as it is (at most the check
/// tolerance) measures at most that tolerance on the public function too. This checks it
/// on the loops of wide units; the test fails if one of their answers is above it. It is
/// not a bound for every factorized answer: one above the tolerance is refined, and a
/// refined answer is accepted up to 1e-9, or by the last rescue stage on a test with a
/// floor.
#[test]
fn the_public_error_of_a_factorized_answer_is_at_most_the_check_tolerance() {
    let options = Options::default();
    for decades in [8.0, 26.0] {
        let a = wide_range_loop(60, 0.99, decades, 1);
        let lu = Symbolic::new(&a, &options).unwrap().factor(&a).unwrap();
        for b in [vec![1.0; a.n()], unit_demand(a.n(), 15)] {
            for transpose in [false, true] {
                let mut x = b.clone();
                common::solve(&lu, &mut x, transpose).unwrap();
                let error =
                    a.componentwise_backward_error(&x, &b, &mut vec![0.0; a.n()], transpose);
                assert!(
                    error <= options.check_tolerance,
                    "{decades} decades, transposed {transpose}: {error:.2e}"
                );
            }
        }
    }
}

/// Every answer GMRES accepts has a componentwise backward error of at most 1e-13 on each
/// loop, and, measured by the public function on the whole matrix, of at most 1e-13 plus
/// the rounding of the residual: the right-hand side of a loop holds the contribution of
/// the blocks solved before it, which is rounded in each row by up to p · u of the row's
/// terms (p the entries of the row of [A b], u = 2⁻⁵³), and the same rounding comes again
/// in the residual the public function computes. Over the matrices of these tests, a
/// table of the synthetic generators, two ecoinvent-like matrices and the loops of wide
/// units. GMRES must answer some of them, so that a GMRES that declines everything cannot
/// pass.
#[test]
fn every_answer_of_gmres_measures_at_most_1e_13_on_the_public_error() {
    let (chain, chain_demand) = chain_into_a_ring(20, 0.999);
    let dense = fastlca_test_matrices::dense(400, 0.3, 5);
    let (eco, eco_other) = (common::eco(2000, 1), common::eco(3000, 7));
    let (wide8, wide26) = (wide_range_loop(60, 0.99, 8.0, 1), wide_range_loop(60, 0.99, 26.0, 1));
    let cases: Vec<(&str, &Csc, Vec<Vec<f64>>)> = vec![
        ("chain into a ring", &chain, vec![chain_demand]),
        ("dense(400)", &dense, vec![vec![1.0; 400], unit_demand(400, 3)]),
        ("eco(2000)", &eco, vec![vec![1.0; 2000], unit_demand(2000, 1000), unit_demand(2000, 7)]),
        ("eco(3000)", &eco_other, vec![vec![1.0; 3000], unit_demand(3000, 1500)]),
        ("8 decades", &wide8, vec![vec![1.0; 60], unit_demand(60, 15)]),
        ("26 decades", &wide26, vec![vec![1.0; 60], unit_demand(60, 15)]),
    ];
    let mut by_gmres = 0;
    for (label, a, demands) in cases {
        for transpose in [false, true] {
            // the most entries in a row of [op(A) b]
            let entries = if transpose {
                a.colptr().windows(2).map(|w| w[1] - w[0]).max()
            } else {
                a.transpose().colptr().windows(2).map(|w| w[1] - w[0]).max()
            };
            let rounding = 2.0 * (entries.unwrap() + 1) as f64 * 2f64.powi(-53);
            let mut plan = GmresPlan::new(a, transpose, Preconditioner::Auto).unwrap();
            for b in &demands {
                let (stats, x) = solve_as_the_cache_does(&mut plan, a, b);
                if !stats.converged || stats.loops == 0 {
                    continue;
                }
                by_gmres += 1;
                assert!(
                    stats.backward_error <= 1e-13,
                    "{label}, transposed {transpose}: {stats:?}"
                );
                let error = a.componentwise_backward_error(&x, b, &mut vec![0.0; a.n()], transpose);
                assert!(
                    error <= 1e-13 + rounding,
                    "{label}, transposed {transpose}: {error:.2e} on the whole matrix, {stats:?}"
                );
            }
        }
    }
    // not an exact count: near 1e-13 the rounding of the BLAS decides accept or decline
    assert!(by_gmres > 0, "answers by GMRES");
}
