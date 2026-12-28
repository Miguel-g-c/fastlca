//! Monte Carlo of a technology matrix. The module is private: the doc of [`monte_carlo`]
//! is the one users read.

use crate::Error;
use crate::impacts::count;
use fastlca_solver::iterative::GmresPlan;
use fastlca_solver::{Csc, Factorization, Symbolic};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};

/// Lognormal uncertainty of some entries of A, for [`monte_carlo`]: in each draw the
/// entry at `positions[i]` of `a.values()` becomes its value times exp(`scale[i]` · z),
/// with z standard normal. The value in `a` is the median of the draws.
pub struct Lognormal<'a> {
    positions: &'a [u32],
    scale: &'a [f64],
}

impl<'a> Lognormal<'a> {
    /// The uncertain entries: their positions in `a.values()` and the standard deviation
    /// of the underlying normal of each, one scale per position. A position outside the
    /// values of `a` is an error of [`monte_carlo`], the first call that has `a`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] when `positions` and `scale` have different lengths.
    pub fn new(positions: &'a [u32], scale: &'a [f64]) -> Result<Self, Error> {
        if positions.len() != scale.len() {
            return Err(Error::InvalidInput(format!(
                "uncertain entries need one scale per position: {} and {}",
                count(positions.len(), "position"),
                count(scale.len(), "scale")
            )));
        }
        Ok(Lognormal { positions, scale })
    }
}

/// The check tolerance of the factorization a draw falls back to, at most: the
/// componentwise backward error (the plain per-row measure of the solver's check) at which
/// GMRES accepts an answer, a constant of the solver that is not public. One bar per
/// run, whatever the route of a draw: without it, a fallback solve the check accepts at
/// the default 1e-10 can be a thousand times less accurate than the GMRES draws of the
/// same run.
const FALLBACK_CHECK_TOLERANCE: f64 = 1e-13;

/// What a run of [`monte_carlo`] did.
#[non_exhaustive]
#[derive(Debug, Default, Clone)]
pub struct MonteCarloStats {
    /// The number of draws.
    pub draws: usize,
    /// Draws that went to the LU, because GMRES declined or was not tried.
    pub lu_fallbacks: usize,
    /// Draws without an answer: their score is NaN.
    pub failed_draws: usize,
    /// Why the first of them failed, in the order of the draws. None when none failed, and
    /// when the solver gave no reason (single precision or the check off, where NaN can be
    /// what the factors give).
    pub first_error: Option<Error>,
    /// Products with the matrix in GMRES, over all draws.
    pub matvecs: usize,
    /// The time of the run, in seconds.
    pub seconds: f64,
}

/// The seed of the generator of draw `draw` of the [`monte_carlo`] run `seed`: two rounds
/// of SplitMix64 over (seed, draw), so runs with consecutive seeds share no draws (seed +
/// draw would make run s+1 the run s shifted by one). The generator is
/// `rand::rngs::StdRng` (ChaCha12 in rand 0.10). For a program that checks a run by
/// drawing the same values.
pub fn monte_carlo_draw_seed(seed: u64, draw: u64) -> u64 {
    let mix = |mut z: u64| {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    mix(mix(seed) ^ draw.wrapping_mul(0xD6E8_FEB8_6659_FD93))
}

/// Runs `draws` Monte Carlo draws of the uncertain entries of `a` and returns the score
/// of each, score = `weights` · x with A(draw) x = `demand` (for an LCIA score `weights`
/// is Bᵀ c), and what the run did.
///
/// Each draw samples the uncertain entries ([`Lognormal`]) straight into the values of
/// the fixed pattern and solves without a factorization: GMRES on the cyclic core,
/// started at the solution of the mean matrix. When GMRES declines, the draw is solved
/// by an LU made from the caller's analysis (`analysis`, below).
///
/// Every draw is checked against the bar of GMRES, whatever its route: GMRES accepts an
/// answer only when its componentwise backward error (the plain per-row measure of the
/// check of `fastlca_solver`) is at most 1e-13, and the LU of a draw it declines is
/// checked against the caller's check tolerance or 1e-13, whichever is lower. A fallback
/// solve above that is refined toward 1e-13 and accepted where refinement stops
/// improving if it is then at most 1e-9, as any checked solve, else the rescue stages of
/// the check follow; with `Precision::F32` or the check off it is not checked at all.
/// Draws far from the mean values need it: a fallback solve accepted at the default
/// tolerance can be a thousand times less accurate than the GMRES draws of the same run.
/// The bar costs only the draws it refines (a solve more for each refinement step), and
/// nothing when no draw falls back.
///
/// Draw d uses its own generator, seeded with [`monte_carlo_draw_seed`]`(seed, d)`, so
/// the scores do not depend on the number of threads. The random streams are those of
/// `rand::rngs::StdRng`: another program that samples the same distributions gets the
/// same statistics, not the same bits.
///
/// `threads` draws run at a time (0: every core, and more than `Options::MAX_THREADS` as
/// that many: `Options::resolve_thread_count`), each on one thread, on a pool made for
/// the call and ended with it (none for 1: the draws run on the calling thread). No work
/// goes to rayon's global pool. Called from a thread of another rayon pool, the call
/// waits like a plain blocking call: that thread runs none of its pool's jobs meanwhile.
///
/// `analysis` is the analysis of the pattern of `a`, from `Symbolic::new` or from a
/// `Cache`: the function makes none, so a caller that runs it again, or has already
/// factorized the matrix, pays for the analysis once. Its options are those of the LU a
/// draw falls back to, except the thread count, which is not used, and the check
/// tolerance, which is at most 1e-13 there (above); its `check_finite` is also that of the
/// GMRES solve of each draw. The solve at the mean values, the start of every draw, keeps
/// the caller's check tolerance. Each thread keeps one factorization that it refactorizes.
/// Where the rows are aligned, their order is the one `analysis` was made with.
/// `uncertain` says which entries are drawn ([`Lognormal`]).
///
/// A draw whose solve fails scores NaN and the others keep their scores:
/// [`MonteCarloStats::failed_draws`] counts them, and [`MonteCarloStats::first_error`] says
/// why. A mean over the scores has to leave them out.
///
/// # Errors
///
/// [`Error::InvalidInput`] when `demand` or `weights` does not have one value per row of `a`
/// or has one that is not finite, and when a position of `uncertain` is outside the values
/// of `a` (at or beyond `a.nnz()`). The solver's `PatternMismatch` when `analysis` is the
/// analysis of another pattern. No draw is made then.
///
/// # Panics
///
/// When the operating system refuses to start the threads.
///
/// # Example
///
/// ```
/// use fastlca::{monte_carlo, Lognormal};
/// use fastlca::solver::{Csc, Options, Precision, Symbolic};
///
/// # fn main() -> Result<(), fastlca::Error> {
/// // A = [ 2.0  0.0 ]
/// //     [-1.0  1.0 ], with the entry (1, 0), the second of `a.values()`, uncertain
/// let a = Csc::from_triplets(2, vec![(0, 0, 2.0), (1, 0, -1.0), (1, 1, 1.0)]);
/// let sym = Symbolic::new(&a, &Options::new(Precision::F64))?;
/// let uncertain = Lognormal::new(&[1], &[0.1])?;
/// let (demand, weights) = ([2.0, 0.0], [1.0, 3.0]);
///
/// let (scores, stats) = monte_carlo(&a, &uncertain, &demand, &weights, 100, 7, 1, &sym)?;
/// assert_eq!((scores.len(), stats.draws, stats.failed_draws), (100, 100, 0));
/// // the score at the mean values is 4, and the mean of the scores is close to it
/// let mean = scores.iter().sum::<f64>() / 100.0;
/// assert!((mean - 4.0).abs() < 0.1);
///
/// // the same seed gives the same scores, on any number of threads
/// let (again, _) = monte_carlo(&a, &uncertain, &demand, &weights, 100, 7, 4, &sym)?;
/// assert_eq!(scores, again);
/// # Ok(())
/// # }
/// ```
#[allow(clippy::too_many_arguments)]
pub fn monte_carlo(
    a: &Csc,
    uncertain: &Lognormal,
    demand: &[f64],
    weights: &[f64],
    draws: usize,
    seed: u64,
    threads: usize,
    analysis: &Symbolic,
) -> Result<(Vec<f64>, MonteCarloStats), Error> {
    use rayon::prelude::*;
    inputs_fit(a, uncertain, demand, weights)?;
    if !analysis.same_pattern(a) {
        return Err(fastlca_solver::Error::PatternMismatch.into());
    }
    // (the same precision, so the same analysis: `with_options` gives it)
    let one_thread_analysis = analysis
        .with_options(analysis.options().threads(1))
        .expect("the options differ in the thread count only");
    // the factorization of the draws GMRES declines: held to its bar (negative or not
    // finite is the default tolerance, 1e-10, so the bar too)
    let caller_tolerance = analysis.options().check_tolerance;
    let fallback_tolerance = if caller_tolerance.is_finite() && caller_tolerance >= 0.0 {
        caller_tolerance.min(FALLBACK_CHECK_TOLERANCE)
    } else {
        FALLBACK_CHECK_TOLERANCE
    };
    let fallback_analysis = one_thread_analysis
        .with_options(one_thread_analysis.options().check_tolerance(fallback_tolerance))
        .expect("the options differ in the check tolerance only");
    let t0 = std::time::Instant::now();
    // solution at the mean values: the warm start of every draw
    // (by LU, always: the result must not depend on what the process solved before)
    let mut warm_start = demand.to_vec();
    let mean = one_thread_analysis.factor(a).and_then(|lu| lu.solve(&mut warm_start));
    if mean.is_err() || warm_start.iter().any(|v| !v.is_finite()) {
        // (a matrix that cannot be solved at its mean values: every draw starts from zero)
        warm_start.iter_mut().for_each(|v| *v = 0.0);
    }
    // (every error of the plan or of its solve means the LU, as GMRES declining does)
    let first_plan = GmresPlan::new(a, false, fastlca_solver::iterative::Preconditioner::Auto)
        .ok()
        .map(|mut plan| {
            plan.set_check_finite(one_thread_analysis.options().check_finite);
            plan
        });
    struct DrawState {
        plan: Option<GmresPlan>,
        matrix: Csc,
        lu: Option<Factorization>,
    }
    struct Draw {
        score: f64,
        matvecs: usize,
        by_lu: bool,
        error: Option<fastlca_solver::Error>,
    }
    let run_draw = |state: &mut DrawState, d: usize, try_gmres: bool| -> Draw {
        let mut rng = StdRng::seed_from_u64(monte_carlo_draw_seed(seed, d as u64));
        let values = state.matrix.values_mut();
        values.copy_from_slice(a.values());
        for (&p, &s) in uncertain.positions.iter().zip(uncertain.scale) {
            let z: f64 = StandardNormal.sample(&mut rng);
            values[p as usize] *= (s * z).exp();
        }
        let mut x = warm_start.clone();
        let mut matvecs = 0;
        let mut converged = false;
        if let (true, Some(plan)) = (try_gmres, state.plan.as_mut()) {
            // (the matrix of the draw is `a` with new values: no pattern to compare. The
            // tolerance sets only the target of a cycle, an answer is accepted at 1e-13.
            // `Cache::solve_once` passes 1e-15 for it: one value for both would change
            // which draws, or which one-shot solves, GMRES answers, so each keeps its own)
            if let Ok(gmres_stats) =
                plan.solve_values(state.matrix.values(), demand, &mut x, 1e-14, 60, 150)
            {
                matvecs = gmres_stats.matvecs;
                converged = gmres_stats.converged;
            }
        }
        let mut error = None;
        if !converged {
            x.copy_from_slice(demand);
            // the factorization of this thread, made at its first draw that needs one
            let solved = match &mut state.lu {
                Some(lu) => {
                    lu.refactor_values(state.matrix.values()).and_then(|()| lu.solve(&mut x))
                }
                None => fallback_analysis
                    .factor(&state.matrix)
                    .and_then(|lu| state.lu.insert(lu).solve(&mut x)),
            };
            error = solved.err();
        }
        let score = match &error {
            None => x.iter().zip(weights).map(|(p, q)| p * q).sum(),
            Some(_) => f64::NAN,
        };
        Draw { score, matvecs, by_lu: !converged, error }
    };
    let new_state = || DrawState { plan: first_plan.clone(), matrix: a.clone(), lu: None };
    // The first draws decide, for the whole run, whether GMRES is worth attempting: on a
    // matrix it keeps declining (rows partly out of order), every draw would pay for the
    // attempt and then for the LU. Decided on fixed draws, so the result of a run does
    // not depend on the number of threads.
    let lead_draws = draws.min(8);
    let mut first_state = new_state();
    let mut results: Vec<Draw> =
        (0..lead_draws).map(|d| run_draw(&mut first_state, d, true)).collect();
    let try_gmres = results.iter().filter(|r| r.by_lu).count() * 4 < lead_draws.max(1) * 3;
    let threads = fastlca_solver::Options::resolve_thread_count(threads);
    // (no pool when no draw is left after the first ones)
    let rest: Vec<Draw> = if threads > 1 && draws > lead_draws {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("monte_carlo could not start its threads");
        let run_rest = || {
            pool.install(|| {
                (lead_draws..draws)
                    .into_par_iter()
                    .map_init(new_state, |state, d| run_draw(state, d, try_gmres))
                    .collect()
            })
        };
        if rayon::current_thread_index().is_some() {
            // called from a thread of another rayon pool: waiting in `install`, that
            // thread would run its own pool's jobs (the caller's). A plain thread waits
            // for the draws instead, and the caller waits for it. The same rule as
            // `Pool::install` in the solver crate (`threads.rs`), repeated here so that
            // the solver keeps no public item for it; the test of this one is
            // `a_call_from_another_pool_runs_none_of_its_jobs` in `tests/nesting.rs`
            std::thread::scope(|s| s.spawn(run_rest).join())
                .unwrap_or_else(|p| std::panic::resume_unwind(p))
        } else {
            run_rest()
        }
    } else {
        (lead_draws..draws).map(|d| run_draw(&mut first_state, d, try_gmres)).collect()
    };
    results.extend(rest);
    let stats = MonteCarloStats {
        draws,
        lu_fallbacks: results.iter().filter(|r| r.by_lu).count(),
        failed_draws: results.iter().filter(|r| r.score.is_nan()).count(),
        first_error: results.iter().find_map(|r| r.error.clone()).map(Error::Solver),
        matvecs: results.iter().map(|r| r.matvecs).sum(),
        seconds: t0.elapsed().as_secs_f64(),
    };
    Ok((results.into_iter().map(|r| r.score).collect(), stats))
}

/// `Error::InvalidInput` unless the inputs of a run belong to the matrix.
fn inputs_fit(
    a: &Csc,
    uncertain: &Lognormal,
    demand: &[f64],
    weights: &[f64],
) -> Result<(), Error> {
    for (values, name) in [(demand, "demand"), (weights, "weights")] {
        if values.len() != a.n() {
            return Err(Error::InvalidInput(format!(
                "{name} of {} for a matrix of {}",
                count(values.len(), "value"),
                count(a.n(), "row")
            )));
        }
        if let Some(row) = values.iter().position(|v| !v.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "{name} with a value that is not finite in row {row}"
            )));
        }
    }
    match uncertain.positions.iter().find(|&&p| p as usize >= a.nnz()) {
        Some(p) => Err(Error::InvalidInput(format!(
            "an uncertain entry at position {p} of a matrix of {}",
            count(a.nnz(), "value")
        ))),
        None => Ok(()),
    }
}
