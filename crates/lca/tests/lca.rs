//! The LCA calculations against independent ways of getting the same numbers: forward
//! solves, finite differences, a second run.

use fastlca::solver::{Cache, Csc, Error as SolverError};
use fastlca::solver::{Factorization, Options, Precision, Symbolic};
use fastlca::{CharacterizedInterventions, Error, impact_intensities, score_gradient};
use fastlca::{Lognormal, monte_carlo};
use fastlca_test_matrices as test_matrices;

fn eco(n: usize, seed: u64) -> Csc {
    test_matrices::eco(n, seed, &test_matrices::EcoParams::default())
}

/// `a` with every entry off the diagonal times `factor`: for 3 or 10, values that are not
/// diagonally dominant, on which GMRES declines and the LU answers.
fn off_diagonal_times(mut a: Csc, factor: f64) -> Csc {
    let (colptr, rowidx) = (a.colptr().to_vec(), a.rowidx().to_vec());
    for j in 0..a.n() {
        for p in colptr[j]..colptr[j + 1] {
            if rowidx[p] != j {
                a.values_mut()[p] *= factor;
            }
        }
    }
    a
}

fn factorized(a: &Csc) -> Factorization {
    Symbolic::new(a, &Options::new(Precision::F64)).unwrap().factor(a).unwrap()
}

/// Entry (c, j) of the intensity matrix is the impact c of one unit of product j: what a
/// forward solve for that unit, then the row c of C·B, gives.
#[test]
fn impact_intensities_are_the_impacts_of_one_unit_of_each_product() {
    let a = eco(1200, 81);
    let (n, q) = (a.n(), 4);
    let values = test_matrices::impacts(n, q, 200, 5);
    let imp = CharacterizedInterventions::new(q, values).unwrap();
    let s = factorized(&a);
    let lam = impact_intensities(&s, &imp).unwrap();
    assert_eq!(lam.len(), n * q);
    for j in [0, 1, n / 3, n / 2, n - 1] {
        let mut x = vec![0f64; n];
        x[j] = 1.0;
        s.solve(&mut x).unwrap();
        for c in 0..q {
            let direct: f64 = (0..n).map(|i| imp.values()[i * q + c] * x[i]).sum();
            let rel = (lam[j * q + c] - direct).abs() / direct.abs().max(f64::MIN_POSITIVE);
            assert!(
                rel < 1e-9,
                "indicator {c} of product {j}: intensity {} vs forward solve {direct} (rel {rel:e})",
                lam[j * q + c]
            );
        }
    }
}

/// The adjoint gradient of a score (two solves) against central finite differences (two
/// factorizations per coefficient), on the ten coefficients the score is most sensitive to.
#[test]
fn adjoint_gradient_matches_finite_differences() {
    let a = eco(800, 61);
    let values = test_matrices::impacts(a.n(), 4, 200, 7);
    let imp = CharacterizedInterventions::new(4, values).unwrap();
    let mut f = vec![0f64; a.n()];
    f[a.n() / 2] = 1.0;
    let (g, score) = score_gradient(&a, &factorized(&a), &imp, &f, 0).unwrap();
    let score_of = |b: &Csc| -> f64 {
        let mut x = f.clone();
        factorized(b).solve(&mut x).unwrap();
        (0..b.n()).map(|j| imp.values()[j * imp.indicators()] * x[j]).sum()
    };
    assert!((score - score_of(&a)).abs() <= 1e-9 * score.abs());
    let mut idx: Vec<usize> = (0..g.len()).collect();
    idx.sort_by(|&x, &y| g[y].abs().partial_cmp(&g[x].abs()).unwrap());
    for &p in idx.iter().take(10) {
        let h = 1e-5 * a.values()[p].abs();
        let (mut up, mut dn) = (a.clone(), a.clone());
        up.values_mut()[p] += h;
        dn.values_mut()[p] -= h;
        let fd = (score_of(&up) - score_of(&dn)) / (2.0 * h);
        let rel = (fd - g[p]).abs() / g[p].abs();
        assert!(
            rel < 1e-4,
            "coefficient {p}: adjoint {} vs finite difference {fd} (rel {rel:e})",
            g[p]
        );
    }
}

/// The values of C·B are whole processes: a length that is not a multiple of the number
/// of indicators is refused, and so are values without an indicator.
#[test]
fn characterized_interventions_refuse_values_that_are_not_whole_processes() {
    let two = CharacterizedInterventions::new(2, vec![1.0, 0.0, 3.0, 5.0]).unwrap();
    assert_eq!((two.indicators(), two.processes()), (2, 2));
    for (indicators, len) in [(2, 3), (3, 4), (2, 1), (0, 1)] {
        let got = CharacterizedInterventions::new(indicators, vec![1.0; len]);
        assert!(
            matches!(got, Err(Error::InvalidInput(_))),
            "{indicators} indicators, {len} values: {got:?}"
        );
    }
    let none = CharacterizedInterventions::new(0, Vec::new()).unwrap();
    assert_eq!((none.indicators(), none.processes()), (0, 0));
}

/// Characterized interventions of another number of processes than the matrix has
/// columns, an indicator that is not there, and a demand of another length are refused
/// with a message that names both numbers, not answered from part of the values.
#[test]
fn values_that_do_not_fit_the_matrix_are_refused() {
    // A = [ 2.0  0.0 ]
    //     [-1.0  1.0 ]
    let a = Csc::from_triplets(2, vec![(0, 0, 2.0), (1, 0, -1.0), (1, 1, 1.0)]);
    let lu = factorized(&a);
    let invalid = |got: Result<Vec<f64>, Error>, numbers: [&str; 2], what: &str| match got {
        Err(Error::InvalidInput(why)) => {
            assert!(numbers.iter().all(|n| why.contains(n)), "{what}: {why}")
        }
        other => panic!("{what}: {other:?}"),
    };
    for processes in [1, 3] {
        let imp = CharacterizedInterventions::new(1, vec![1.0; processes]).unwrap();
        let p = processes.to_string();
        invalid(impact_intensities(&lu, &imp), [&p, "2"], "impact_intensities");
        invalid(
            score_gradient(&a, &lu, &imp, &[1.0, 0.0], 0).map(|g| g.0),
            [&p, "2"],
            "score_gradient",
        );
    }
    let imp = CharacterizedInterventions::new(2, vec![1.0, 0.0, 3.0, 5.0]).unwrap();
    invalid(
        score_gradient(&a, &lu, &imp, &[1.0, 0.0], 2).map(|g| g.0),
        ["indicator 2", "2 indicators"],
        "indicator",
    );
    for demand in [&[][..], &[1.0][..], &[1.0, 0.0, 0.0, 0.0][..]] {
        let len = demand.len().to_string();
        invalid(score_gradient(&a, &lu, &imp, demand, 0).map(|g| g.0), [&len, "2"], "demand");
    }
}

/// A solve that fails ends the calculation with its error: no intensities and no
/// gradient are made from numbers that were not checked.
#[test]
fn a_failed_solve_is_the_error_of_the_calculation() {
    // the first product cannot be supplied in f64 (see `accuracy` in the solver's tests)
    let a = Csc::from_triplets(2, vec![(0, 0, 1e-310), (1, 1, 2.0)]);
    let imp = CharacterizedInterventions::new(1, vec![1.0, 1.0]).unwrap();
    let lu = factorized(&a);
    assert!(matches!(
        impact_intensities(&lu, &imp),
        Err(Error::Solver(SolverError::AccuracyNotReached { .. }))
    ));
    assert!(matches!(
        score_gradient(&a, &lu, &imp, &[1.0, 0.0], 0),
        Err(Error::Solver(SolverError::AccuracyNotReached { .. }))
    ));
    // a factorization of another pattern is refused before any solve
    let other = Csc::from_triplets(2, vec![(0, 0, 1.0), (1, 0, -0.5), (1, 1, 2.0)]);
    assert!(matches!(
        score_gradient(&other, &lu, &imp, &[1.0, 0.0], 0),
        Err(Error::Solver(SolverError::PatternMismatch))
    ));
}

/// A run whose inputs don't belong to the matrix is refused with the reason, before any
/// draw: not a score cut short, and not some scores and some NaN.
#[test]
fn monte_carlo_refuses_inputs_that_do_not_fit_the_matrix() {
    assert!(matches!(Lognormal::new(&[0, 1], &[0.1]), Err(Error::InvalidInput(_))));

    let a = eco(200, 5);
    let n = a.n();
    let ones = vec![1.0; n];
    let with = |row: usize, value: f64| {
        let mut v = ones.clone();
        v[row] = value;
        v
    };
    let opts = Options::new(Precision::Mixed);
    let analysis = Symbolic::new(&a, &opts).unwrap();
    let run = |positions: &[u32], demand: &[f64], weights: &[f64], analysis: &Symbolic| {
        let scale = vec![0.1; positions.len()];
        let uncertain = Lognormal::new(positions, &scale).unwrap();
        monte_carlo(&a, &uncertain, demand, weights, 12, 0, 1, analysis)
    };
    assert!(run(&[0], &ones, &ones, &analysis).is_ok());
    let outside = a.nnz() as u32;
    for (positions, demand, weights, says) in [
        (vec![0], ones[1..].to_vec(), ones.clone(), "demand of 199 values"),
        (vec![0], ones.clone(), ones[1..].to_vec(), "weights of 199 values"),
        (vec![0], with(7, f64::NAN), ones.clone(), "row 7"),
        (vec![0], ones.clone(), with(3, f64::INFINITY), "row 3"),
        (vec![0, outside], ones.clone(), ones.clone(), "position"),
    ] {
        match run(&positions, &demand, &weights, &analysis) {
            Err(Error::InvalidInput(why)) => assert!(why.contains(says), "{says}: {why}"),
            other => panic!("{says}: {other:?}"),
        }
    }
    let other = Symbolic::new(&eco(200, 6), &opts).unwrap();
    assert!(!other.same_pattern(&a));
    let got = run(&[0], &ones, &ones, &other);
    assert!(matches!(got, Err(Error::Solver(SolverError::PatternMismatch))), "{got:?}");
}

/// A draw without an answer is NaN, is counted, and leaves its reason. The other draws keep
/// their scores.
#[test]
fn monte_carlo_counts_the_draws_that_fail_and_says_why() {
    use rand::{SeedableRng, rngs::StdRng};
    use rand_distr::{Distribution, StandardNormal};
    // product 0 needs v of product 1, and v is drawn with a scale of 1,000: beyond the
    // range of f64 for about one draw in four, else a number or almost nothing
    let a = Csc::from_triplets(2, vec![(0, 0, 1.0), (1, 0, -1.0), (1, 1, 1.0)]);
    let (seed, draws) = (3, 40);
    let uncertain = Lognormal::new(&[1], &[1000.0]).unwrap();
    let expected: Vec<f64> = (0..draws)
        .map(|d| {
            let mut rng = StdRng::seed_from_u64(fastlca::monte_carlo_draw_seed(seed, d as u64));
            let z: f64 = StandardNormal.sample(&mut rng);
            (1000.0 * z).exp()
        })
        .collect();
    let sym = Symbolic::new(&a, &Options::new(Precision::F64)).unwrap();
    for threads in [1, 3] {
        let (scores, stats) =
            monte_carlo(&a, &uncertain, &[1.0, 0.0], &[0.0, 1.0], draws, seed, threads, &sym)
                .unwrap();
        for (d, (score, v)) in scores.iter().zip(&expected).enumerate() {
            let right = if v.is_finite() { (score - v).abs() <= 1e-12 * v } else { score.is_nan() };
            assert!(right, "draw {d}: {score:e}, the entry is {v:e}");
        }
        let failed = expected.iter().filter(|v| !v.is_finite()).count();
        assert!(failed > 0 && failed < draws);
        assert_eq!(stats.failed_draws, failed);
        assert!(
            matches!(stats.first_error, Some(Error::Solver(SolverError::NonFiniteMatrix))),
            "{stats:?}"
        );
    }

    let uncertain = Lognormal::new(&[], &[]).unwrap();
    let singular = Csc::from_triplets(2, vec![(0, 0, 1.0), (1, 0, 1.0), (0, 1, 1.0), (1, 1, 1.0)]);
    let sym = Symbolic::new(&singular, &Options::new(Precision::F64)).unwrap();
    let (scores, stats) =
        monte_carlo(&singular, &uncertain, &[1.0, 0.0], &[1.0, 1.0], 10, 0, 1, &sym).unwrap();
    assert!(scores.iter().all(|v| v.is_nan()) && stats.failed_draws == 10);
    assert!(
        matches!(stats.first_error, Some(Error::Solver(SolverError::Singular(_)))),
        "{stats:?}"
    );
}

/// Monte Carlo runs with consecutive seeds share no draws, and a run is reproducible bit
/// for bit whatever the process solved before and however many threads it uses.
#[test]
fn monte_carlo_seeds_and_reproducibility() {
    let a = eco(1500, 76);
    let n = a.n();
    // every off-diagonal entry is uncertain
    let index: Vec<u32> = (0..a.nnz() as u32)
        .filter(|&p| {
            let j = a.colptr().partition_point(|&c| c <= p as usize) - 1;
            a.rowidx()[p as usize] != j
        })
        .collect();
    let scale = vec![0.2f64; index.len()];
    let unc = Lognormal::new(&index, &scale).unwrap();
    let mut demand = vec![0f64; n];
    demand[n / 3] = 1.0;
    let weights: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
    let solver = Options::new(Precision::F64);
    let sym = Symbolic::new(&a, &solver).unwrap();
    let run = |seed: u64, threads: usize| {
        monte_carlo(&a, &unc, &demand, &weights, 24, seed, threads, &sym).unwrap().0
    };
    let s0 = run(0, 1);
    let s1 = run(1, 1);
    assert_eq!(s0.len(), 24);
    assert!(s0.iter().all(|v| v.is_finite()));
    assert!(s0.iter().all(|v| !s1.contains(v)), "runs with seeds 0 and 1 share draws");
    // other work in between, then the same seed again, with other thread counts
    let (cache, mut x) = (Cache::new(), demand.clone());
    cache.solve_once(&a, &mut x, &solver, false).unwrap();
    cache.solve_once(&a, &mut x, &solver, true).unwrap();
    assert_eq!(s0, run(0, 1));
    assert_eq!(s0, run(0, 3));
}

/// Monte Carlo factorizes from the analysis the caller gives it and makes none of its
/// own. The same analysis from a cache, or with another thread count in its options, gives
/// the same scores to the bit (a draw runs on one thread).
#[test]
fn monte_carlo_factorizes_from_the_analysis_of_the_caller() {
    // values that are not diagonally dominant: GMRES declines on the draws, each one
    // needs the LU
    let a = off_diagonal_times(eco(3000, 81), 10.0);
    let n = a.n();
    let index: Vec<u32> = (0..a.nnz() as u32)
        .filter(|&p| a.rowidx()[p as usize] != a.colptr().partition_point(|&c| c <= p as usize) - 1)
        .collect();
    let scale = vec![1.5f64; index.len()];
    let unc = Lognormal::new(&index, &scale).unwrap();
    let mut demand = vec![0f64; n];
    demand[n / 3] = 1.0;
    let weights: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
    let run = |sym: &Symbolic, threads: usize| {
        monte_carlo(&a, &unc, &demand, &weights, 24, 5, threads, sym).unwrap()
    };
    let opts = Options::new(Precision::F64);
    let (scores, stats) = run(&Symbolic::new(&a, &opts).unwrap(), 1);
    assert!(
        stats.lu_fallbacks >= 16 && scores.iter().all(|v| v.is_finite()),
        "{} of 24 by LU",
        stats.lu_fallbacks
    );

    // the analysis kept by a cache, first and as a hit, with 1 and 3 threads
    let cache = Cache::new();
    let (first, hit) = cache.analyze(&a, &opts).unwrap();
    assert!(!hit);
    let (kept, hit) = cache.analyze(&a, &opts.threads(4)).unwrap();
    assert!(hit && kept.options().threads == 4);
    for (sym, threads) in [(&first, 1), (&kept, 1), (&kept, 3)] {
        assert_eq!(
            run(sym, threads).0,
            scores,
            "{} threads in the options, {threads} draws at a time",
            sym.options().threads
        );
    }
}

/// In mixed precision too the scores don't depend on the threads: each thread keeps one
/// factorization, and what a hard draw taught it (f32 factors are not enough) must not
/// reach the draws after it.
#[test]
fn monte_carlo_in_mixed_precision_gives_the_same_scores_on_any_number_of_threads() {
    // (values far from diagonally dominant: the draws need the LU, and some need f64 factors)
    let a = off_diagonal_times(eco(3000, 81), 10.0);
    let n = a.n();
    let index: Vec<u32> = (0..a.nnz() as u32)
        .filter(|&p| a.rowidx()[p as usize] != a.colptr().partition_point(|&c| c <= p as usize) - 1)
        .collect();
    let scale = vec![1.5f64; index.len()];
    let unc = Lognormal::new(&index, &scale).unwrap();
    let mut demand = vec![0f64; n];
    demand[n / 3] = 1.0;
    let weights: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
    let sym = Symbolic::new(&a, &Options::new(Precision::Mixed)).unwrap();
    let run = |threads: usize| {
        let (scores, stats) =
            monte_carlo(&a, &unc, &demand, &weights, 48, 5, threads, &sym).unwrap();
        assert!(stats.lu_fallbacks >= 32, "{} of 48 by LU", stats.lu_fallbacks);
        scores
    };
    let one = run(1);
    assert!(one.iter().all(|v| v.is_finite()));
    for threads in [2, 5] {
        assert_eq!(run(threads), one, "{threads} threads");
    }
}

/// A draw that GMRES declines is factorized and solved with the check tolerance at most
/// 1e-13, the bar of a GMRES answer, whatever the caller's analysis says: the default
/// 1e-10, a negative or NaN tolerance (the default they stand for) and a looser one give
/// the scores, bit for bit, of an analysis made with 1e-13. On these draws (values not
/// diagonally dominant, every draw by the LU) the solves of 17 of the 24 draws lie
/// between 1e-13 and 1e-10 unrefined, so without the bar the default would give other
/// scores. (With the entries off the diagonal ten times larger, as in the test above, no
/// solve is above 1e-13 and the test would see nothing.)
///
/// And each score is within what that backward error allows (refinement reaches 1e-13 on
/// these draws): with ω ≤ 1e-13 the residual of each row is at most 1e-13 (|A||x| + |b|)ᵢ,
/// so the score wᵀx moves by at most 1e-13 Σᵢ |yᵢ| (|A||x| + |b|)ᵢ to first order, with
/// Aᵀy = w, plus the rounding of the sum wᵀx (at most n ε Σ |wᵢxᵢ|, ε = `f64::EPSILON`);
/// x and y from the draw's matrix factorized anew, solved to rounding level. The bound is
/// a worst case: scores computed at the default tolerance are within it too; the
/// comparison of the bits is what tells the two apart.
#[test]
fn monte_carlo_holds_the_lu_draws_to_the_bar_of_gmres() {
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand_distr::{Distribution, StandardNormal};
    let a = off_diagonal_times(eco(3000, 81), 3.0);
    let n = a.n();
    let positions: Vec<u32> = (0..a.nnz() as u32)
        .filter(|&p| a.rowidx()[p as usize] != a.colptr().partition_point(|&c| c <= p as usize) - 1)
        .collect();
    let scale = vec![1.5f64; positions.len()];
    let unc = Lognormal::new(&positions, &scale).unwrap();
    let mut demand = vec![0f64; n];
    demand[n / 3] = 1.0;
    let weights: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
    let (draws, seed) = (24, 5);
    let run = |opts: Options| {
        monte_carlo(&a, &unc, &demand, &weights, draws, seed, 1, &Symbolic::new(&a, &opts).unwrap())
            .unwrap()
    };
    let f64_options = Options::new(Precision::F64);
    let (scores, stats) = run(f64_options.check_tolerance(1e-13));
    assert_eq!(stats.lu_fallbacks, draws, "{stats:?}");
    for tolerance in [None, Some(-1.0), Some(f64::NAN), Some(1e-11)] {
        let opts = tolerance.map_or(f64_options, |t| f64_options.check_tolerance(t));
        assert_eq!(run(opts).0, scores, "check tolerance {tolerance:?}");
    }
    let tight = Options::new(Precision::F64).check_tolerance(Options::TIGHT_TOLERANCE);
    for (d, score) in scores.iter().enumerate() {
        // the draw as monte_carlo makes it
        let mut b = a.clone();
        let mut rng = StdRng::seed_from_u64(fastlca::monte_carlo_draw_seed(seed, d as u64));
        for (&p, &s) in positions.iter().zip(&scale) {
            let z: f64 = StandardNormal.sample(&mut rng);
            b.values_mut()[p as usize] *= (s * z).exp();
        }
        let lu = Symbolic::new(&b, &tight).unwrap().factor(&b).unwrap();
        let (mut x, mut y) = (demand.clone(), weights.clone());
        lu.solve(&mut x).unwrap();
        lu.solve_transposed(&mut y).unwrap();
        let want: f64 = weights.iter().zip(&x).map(|(w, x)| w * x).sum();
        // (|A||x| + |b|) row by row
        let mut terms: Vec<f64> = demand.iter().map(|v| v.abs()).collect();
        for j in 0..n {
            for p in b.colptr()[j]..b.colptr()[j + 1] {
                terms[b.rowidx()[p]] += (b.values()[p] * x[j]).abs();
            }
        }
        let moved_by_residual: f64 =
            1e-13 * y.iter().zip(&terms).map(|(y, t)| y.abs() * t).sum::<f64>();
        let rounding_of_sum = n as f64
            * f64::EPSILON
            * weights.iter().zip(&x).map(|(w, x)| (w * x).abs()).sum::<f64>();
        let bound = moved_by_residual + rounding_of_sum;
        assert!(
            (score - want).abs() <= bound,
            "draw {d}: {score:e} against {want:e}, bound {bound:e}"
        );
    }
}

/// Draws far from the mean values (every entry off the diagonal lognormal with scale 1.5)
/// start GMRES from the solution at the mean values, a larger residual than a start from
/// zero, and its error estimate then sits for up to 20 products without halving. GMRES
/// solves 23 of the 24 draws (a rule that asked each cycle to halve the error would
/// decline 19), and each score is that of the draw's matrix factorized anew, its solve
/// refined to rounding level (`Options::TIGHT_TOLERANCE`).
///
/// The reference needs that refinement: a solve below the default tolerance 1e-10 is not
/// refined, and on draw 10, whose score has a condition of 914 (a change of each row's
/// terms by a fraction e moves it by up to 914 e), the unrefined score can be 1.5e-10
/// from the true one, more than the 1e-10 this test allows.
///
/// Draw 16 goes to the factorization. Its error, every row measured against its own
/// terms, stops falling on rows of tiny terms that neither cycles nor sweeps of the
/// preconditioner halve within 32 products, so GMRES declines. Nothing GMRES measures can
/// tell its iterate from a wrong one, and a decline costs one factorization. So the test
/// asks for at most one fallback.
#[test]
fn monte_carlo_far_from_the_mean_values_is_solved_by_gmres() {
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand_distr::{Distribution, StandardNormal};
    let a = eco(3000, 81);
    let n = a.n();
    let positions: Vec<u32> = (0..a.nnz() as u32)
        .filter(|&p| a.rowidx()[p as usize] != a.colptr().partition_point(|&c| c <= p as usize) - 1)
        .collect();
    let scale = vec![1.5f64; positions.len()];
    let mut demand = vec![0f64; n];
    demand[n / 3] = 1.0;
    let weights: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
    let (draws, seed) = (24, 5);
    let sym = Symbolic::new(&a, &Options::new(Precision::F64)).unwrap();
    let (scores, stats) = monte_carlo(
        &a,
        &Lognormal::new(&positions, &scale).unwrap(),
        &demand,
        &weights,
        draws,
        seed,
        1,
        &sym,
    )
    .unwrap();
    assert!(stats.lu_fallbacks <= 1, "{stats:?}");
    for (d, score) in scores.iter().enumerate() {
        // the draw as monte_carlo makes it, factorized and solved to rounding level
        let mut b = a.clone();
        let mut rng = StdRng::seed_from_u64(fastlca::monte_carlo_draw_seed(seed, d as u64));
        for (&p, &s) in positions.iter().zip(&scale) {
            let z: f64 = StandardNormal.sample(&mut rng);
            b.values_mut()[p as usize] *= (s * z).exp();
        }
        let mut x = demand.clone();
        let tight = Options::new(Precision::F64).check_tolerance(Options::TIGHT_TOLERANCE);
        Symbolic::new(&b, &tight).unwrap().factor(&b).unwrap().solve(&mut x).unwrap();
        let want: f64 = weights.iter().zip(&x).map(|(w, x)| w * x).sum();
        assert!((score - want).abs() <= 1e-10 * want.abs(), "draw {d}: {score:e} against {want:e}");
    }
}

/// Without the scans for NaN and infinity (`Options::check_finite` off in the options of
/// the analysis) the scores are the same to the bit, by GMRES and by the LU. A NaN in the
/// matrix is then no panic.
#[test]
fn monte_carlo_without_the_finite_scans_gives_the_same_scores() {
    // draws GMRES answers, and draws of values that are not diagonally dominant, which
    // need the LU
    for (seed, sigma, factor) in [(76u64, 0.2, 1.0), (81, 1.5, 10.0)] {
        let a = off_diagonal_times(eco(1500, seed), factor);
        let n = a.n();
        let index: Vec<u32> = (0..a.nnz() as u32)
            .filter(|&p| {
                a.rowidx()[p as usize] != a.colptr().partition_point(|&c| c <= p as usize) - 1
            })
            .collect();
        let scale = vec![sigma; index.len()];
        let unc = Lognormal::new(&index, &scale).unwrap();
        let mut demand = vec![0f64; n];
        demand[n / 3] = 1.0;
        let weights: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
        let run = |opts: Options, a: &Csc| {
            monte_carlo(a, &unc, &demand, &weights, 12, 5, 2, &Symbolic::new(a, &opts).unwrap())
                .unwrap()
        };
        let on = Options::new(Precision::F64);
        let (scores, stats) = run(on, &a);
        let (unscanned, unscanned_stats) = run(on.check_finite(false), &a);
        assert!(
            scores.iter().zip(&unscanned).all(|(p, q)| p.to_bits() == q.to_bits()),
            "sigma {sigma}: other bits"
        );
        assert_eq!(
            (stats.lu_fallbacks, stats.matvecs),
            (unscanned_stats.lu_fallbacks, unscanned_stats.matvecs),
            "sigma {sigma}"
        );
        assert!(
            if sigma < 1.0 { stats.lu_fallbacks < 12 } else { stats.lu_fallbacks > 0 },
            "sigma {sigma}: {} of 12 by LU",
            stats.lu_fallbacks
        );
        let mut bad = a.clone();
        bad.values_mut()[index[index.len() / 2] as usize] = f64::NAN;
        assert_eq!(run(on.check_finite(false), &bad).0.len(), 12);
    }
}

/// Monte Carlo on one matrix of two databases (an ecoinvent-like one and a dense
/// input-output table bought from by 300 processes): every draw is solved by GMRES, a
/// GMRES for each loop, with no LU, and each score is that of the draw's matrix
/// factorized anew.
#[test]
fn monte_carlo_on_two_databases_in_one_matrix_needs_no_lu() {
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand_distr::{Distribution, StandardNormal};
    let (eco, table) = (eco(4000, 1), test_matrices::dense(1200, 0.3, 5));
    let (n1, m, buyers) = (eco.n(), table.n(), 300);
    let mut t: Vec<(usize, usize, f64)> =
        (0..buyers).map(|k| (n1 + (k * 7) % m, n1 + m + k, -0.1)).collect();
    t.extend((0..buyers).map(|k| (n1 + m + k, n1 + m + k, 1.0)));
    for (at, part) in [(0, &eco), (n1, &table)] {
        for j in 0..part.n() {
            t.extend(
                (part.colptr()[j]..part.colptr()[j + 1])
                    .map(|p| (at + part.rowidx()[p], at + j, part.values()[p])),
            );
        }
    }
    let n = n1 + m + buyers;
    let a = Csc::from_triplets(n, t);
    assert!(
        a.nnz() > 64 * n,
        "the average of the whole matrix says Jacobi, which does not suit the loop of eco"
    );
    let positions: Vec<u32> = (0..a.nnz() as u32).step_by(37).collect();
    let scale = vec![0.05; positions.len()];
    let demand: Vec<f64> = (0..n).map(|i| if i % 11 == 0 { 1.0 } else { 0.0 }).collect();
    let weights: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
    let (draws, seed) = (12, 3);
    let sym = Symbolic::new(&a, &Options::new(Precision::F64)).unwrap();
    let (scores, stats) = monte_carlo(
        &a,
        &Lognormal::new(&positions, &scale).unwrap(),
        &demand,
        &weights,
        draws,
        seed,
        2,
        &sym,
    )
    .unwrap();
    assert_eq!(stats.lu_fallbacks, 0, "{stats:?}");
    for (d, score) in scores.iter().enumerate() {
        // the draw as monte_carlo makes it, factorized and solved
        let mut b = a.clone();
        let mut rng = StdRng::seed_from_u64(fastlca::monte_carlo_draw_seed(seed, d as u64));
        for (&p, &s) in positions.iter().zip(&scale) {
            let z: f64 = StandardNormal.sample(&mut rng);
            b.values_mut()[p as usize] *= (s * z).exp();
        }
        let mut x = demand.clone();
        factorized(&b).solve(&mut x).unwrap();
        let want: f64 = weights.iter().zip(&x).map(|(w, x)| w * x).sum();
        assert!((score - want).abs() <= 1e-10 * want.abs(), "draw {d}: {score:e} against {want:e}");
    }
}
