//! Timings of the solves that reuse the factors of another matrix, of one-shot solves
//! from several threads, of GMRES without factors and of the scans for NaN and infinity,
//! kept so they can be run again. Ignored by default:
//!
//! ```text
//! VECLIB_MAXIMUM_THREADS=1 PROBE_MATRIX=/path/to/matrix.csc \
//!     cargo test --release --test timing -- --ignored --nocapture --test-threads=1
//! ```
//!
//! Without PROBE_MATRIX the matrix is the synthetic eco(4000). `gmres_without_factors`
//! times GMRES with no factors (the typed interface of `iterative`). `finite_scans`
//! times the operations that scan their inputs for NaN and infinity.

use fastlca_solver::{Cache, Csc, Factorization, Options, Precision, SolvedBy, Symbolic};
use std::time::Instant;

fn matrix() -> (String, Csc) {
    match std::env::var("PROBE_MATRIX") {
        Ok(path) if !path.is_empty() => {
            (path.clone(), fastlca_test_matrices::read_binary(std::path::Path::new(&path)).unwrap())
        }
        _ => (
            "eco(4000)".into(),
            fastlca_test_matrices::eco(4000, 7, &fastlca_test_matrices::EcoParams::default()),
        ),
    }
}

/// Every off-diagonal value of `a` multiplied by 1 + `rel` · u, u uniform in [-1, 1].
fn moved(a: &Csc, rel: f64, state: &mut u64) -> Csc {
    let mut b = a.clone();
    for j in 0..a.n() {
        for p in b.colptr()[j]..b.colptr()[j + 1] {
            if b.rowidx()[p] != j {
                *state ^= *state << 13;
                *state ^= *state >> 7;
                *state ^= *state << 17;
                let u = (*state >> 11) as f64 / (1u64 << 53) as f64;
                b.values_mut()[p] *= 1.0 + rel * (2.0 * u - 1.0);
            }
        }
    }
    b
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn factored(opts: Options, a: &Csc) -> Factorization {
    Symbolic::new(a, &opts).unwrap().factor(a).unwrap()
}

/// 16 draws in a batch preconditioned by the factors of the original matrix, and one
/// draw alone against a new analysis, factorization and solve.
#[test]
#[ignore]
fn stale_preconditioner() {
    let (name, a) = matrix();
    let n = a.n();
    let mut rhs = vec![0f64; n];
    rhs[n - 1] = 1.0;
    {
        // once untimed: the first run of the process pays for its page faults
        let s = factored(Options::new(Precision::F64).check(false), &a);
        let mats = vec![moved(&a, 0.01, &mut 1u64); 4];
        s.solve_perturbed_batch(&mats, &rhs, &mut vec![rhs.clone(); 4], 1e-12, 200).unwrap();
    }
    println!(
        "{name}, n = {n}: 16 draws in a batch, tol 1e-12, at most 200 applications (best of 3)"
    );
    println!("| move | precision | check | ms | block applications | converged |");
    for (label, rel) in [("1%", 0.01), ("10%", 0.1)] {
        let mut state = 0x9E3779B97F4A7C15u64;
        let mats: Vec<Csc> = (0..16).map(|_| moved(&a, rel, &mut state)).collect();
        for prec in [Precision::F64, Precision::Mixed] {
            for check in [true, false] {
                let mut best = f64::INFINITY;
                let mut out = (0, 0);
                for _ in 0..3 {
                    // a new factorization each time: what one batch costs, not what an
                    // earlier one left in it
                    let s = factored(Options::new(prec).check(check), &a);
                    let mut x0 = rhs.clone();
                    s.solve(&mut x0).unwrap();
                    let mut xs = vec![x0; mats.len()];
                    let t = Instant::now();
                    let (apps, ok) =
                        s.solve_perturbed_batch(&mats, &rhs, &mut xs, 1e-12, 200).unwrap();
                    best = best.min(ms(t));
                    out = (apps, ok.iter().filter(|&&v| v).count());
                }
                println!("| {label} | {prec:?} | {check} | {best:.2} | {} | {}/16 |", out.0, out.1);
            }
        }
    }
    println!("{name}: one draw, tol 1e-14, at most 60 applications (best of 5)");
    println!("| move | default | check off | from scratch |");
    for (label, rel) in [("1%", 0.01), ("40%", 0.4), ("90%", 0.9), ("300%", 3.0)] {
        let b = moved(&a, rel, &mut 0x9E3779B97F4A7C15u64);
        let mut cells = Vec::new();
        for check in [true, false] {
            let mut best = f64::INFINITY;
            let mut out = None;
            for _ in 0..5 {
                let s = factored(Options::new(Precision::F64).check(check), &a);
                let mut x = rhs.clone();
                s.solve(&mut x).unwrap();
                let t = Instant::now();
                out = s.solve_perturbed(&b, &rhs, &mut x, 1e-14, 60).unwrap();
                best = best.min(ms(t));
            }
            cells.push(match out {
                Some(apps) => format!("{best:.2} ({apps} applications)"),
                None => format!("{best:.2}, not converged"),
            });
        }
        let mut fresh = f64::INFINITY;
        for _ in 0..5 {
            let t = Instant::now();
            let f = factored(Options::new(Precision::F64), &b);
            let mut y = rhs.clone();
            f.solve(&mut y).unwrap();
            fresh = fresh.min(ms(t));
        }
        println!("| {label} | {} | {} | {fresh:.2} |", cells[0], cells[1]);
    }
}

/// `solve_once` on a matrix whose factors are kept, from 1 thread and from 4. Nothing is
/// asserted: the ratio of the two times is printed. Solves with the kept factors run
/// side by side, so the ratio is what the machine alone gives (a solve of 1 column
/// streams the factors through the cache and memory the cores share); a ratio near the
/// number of threads would mean the cached solves wait for each other.
#[test]
#[ignore]
fn solve_once_from_threads() {
    let (name, a) = matrix();
    let n = a.n();
    let opts = Options::new(Precision::F64);
    let cache = Cache::new();
    let solve = || {
        let mut b = vec![0.0; n];
        b[n - 1] = 1.0;
        cache.solve_once(&a, &mut b, &opts, false).unwrap()
    };
    // the first call goes through GMRES, the second factorizes and keeps the factors
    solve();
    solve();
    let best = |f: &dyn Fn()| {
        (0..5)
            .map(|_| {
                let t = Instant::now();
                f();
                ms(t)
            })
            .fold(f64::INFINITY, f64::min)
    };
    let one = best(&|| {
        for _ in 0..8 {
            assert_eq!(solve(), SolvedBy::KeptFactors);
        }
    });
    let four = best(&|| {
        std::thread::scope(|sc| {
            for _ in 0..4 {
                sc.spawn(|| {
                    for _ in 0..8 {
                        assert_eq!(solve(), SolvedBy::KeptFactors);
                    }
                });
            }
        })
    });
    println!(
        "{name}: 8 cached solves on 1 thread {one:.2} ms; 4 threads doing 8 each {four:.2} ms, {:.2} times (best of 5)",
        four / one
    );
}

/// GMRES without factors, the way `Cache::solve_once` answers a matrix it sees for the
/// first time (a new cache each run, so the plan is made and the solve runs), and the way
/// a plan made once solves (the solve alone, then `solve_values`), with 1 and 4 threads. Prints one line per
/// run, `SAMPLE <matrix> <case> <ms>`, so that a script can run two builds in turn and
/// take the best and the median. PROBE_REPS runs per case (default 3), after one untimed.
#[test]
#[ignore]
fn gmres_without_factors() {
    use fastlca_solver::iterative::{GmresPlan, Preconditioner};
    let (name, a) = matrix();
    let name = std::path::Path::new(&name)
        .file_stem()
        .map_or(name.clone(), |s| s.to_string_lossy().into_owned());
    let n = a.n();
    let reps: usize = std::env::var("PROBE_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    // a demand of every product, so that the loops of the economy are reached
    let b = vec![1f64; n];
    // the budget of `solve_once`
    let restart = (2_000_000 / n.max(1)).clamp(20, 120);
    for threads in [1usize, 4] {
        let opts = Options::new(Precision::F64).threads(threads);
        for rep in 0..=reps {
            let cache = Cache::new();
            let mut x = b.clone();
            let t = Instant::now();
            let via = cache.solve_once(&a, &mut x, &opts, false).unwrap();
            let el = ms(t);
            drop(cache);
            assert_eq!(via, SolvedBy::Gmres, "{name}");
            if rep > 0 {
                println!("SAMPLE {name} once_x{threads} {el:.3}");
            }
        }
        let mut plan = GmresPlan::new(&a, false, Preconditioner::Auto).unwrap();
        plan.set_threads(threads);
        for rep in 0..=reps {
            let mut x = vec![0f64; n];
            let t = Instant::now();
            let st = plan.solve(&a, &b, &mut x, 1e-15, restart, 150).unwrap();
            let el = ms(t);
            assert!(st.converged, "{name}: {st:?}");
            if rep > 0 {
                println!("SAMPLE {name} plan_x{threads} {el:.3}");
            }
        }
        // the same solve from the values alone (no comparison of the pattern)
        for rep in 0..=reps {
            let mut x = vec![0f64; n];
            let t = Instant::now();
            let st = plan.solve_values(a.values(), &b, &mut x, 1e-15, restart, 150).unwrap();
            let el = ms(t);
            assert!(st.converged, "{name}: {st:?}");
            if rep > 0 {
                println!("SAMPLE {name} values_x{threads} {el:.3}");
            }
        }
        // and without the scan for NaN and infinity
        plan.set_check_finite(false);
        for rep in 0..=reps {
            let mut x = vec![0f64; n];
            let t = Instant::now();
            let st = plan.solve_values(a.values(), &b, &mut x, 1e-15, restart, 150).unwrap();
            let el = ms(t);
            assert!(st.converged, "{name}: {st:?}");
            if rep > 0 {
                println!("SAMPLE {name} unscanned_x{threads} {el:.3}");
            }
        }
    }
}

/// Whether `finite_scans` scans for NaN and infinity: not with PROBE_CHECK_FINITE=0.
fn check_finite() -> bool {
    std::env::var("PROBE_CHECK_FINITE").map_or(true, |v| v != "0")
}

/// The options of `finite_scans`.
fn scan_options(precision: Precision, threads: usize) -> Options {
    Options::new(precision).threads(threads).check_finite(check_finite())
}

/// `f` run once untimed, then `reps` times, one `SAMPLE <matrix> <case> <ms>` line each.
fn samples<R>(name: &str, case: &str, reps: usize, mut f: impl FnMut() -> R) {
    drop(f());
    for _ in 0..reps {
        let t = Instant::now();
        let r = f();
        let el = ms(t);
        drop(r);
        println!("SAMPLE {name} {case} {el:.3}");
    }
}

/// The operations that scan their inputs for NaN and infinity, with 1 and 4 threads: the
/// first and a cached `Cache::solve_once`, a factorization and a refactorization (f64 and
/// mixed), one solve and 32, a GMRES `solve_values`. Prints one line per run, as
/// `gmres_without_factors`. PROBE_REPS runs per case (default 3), after one untimed.
/// PROBE_CHECK_FINITE=0 turns the scans off (`Options::check_finite`).
#[test]
#[ignore]
fn finite_scans() {
    use fastlca_solver::iterative::{GmresPlan, Preconditioner};
    let (name, a) = matrix();
    let name = std::path::Path::new(&name)
        .file_stem()
        .map_or(name.clone(), |s| s.to_string_lossy().into_owned());
    let n = a.n();
    let reps: usize = std::env::var("PROBE_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let ones = vec![1f64; n];
    let b32: Vec<f64> = (0..n * 32).map(|i| 1.0 + (i / n) as f64 / 32.0).collect();
    let restart = (2_000_000 / n.max(1)).clamp(20, 120);
    for threads in [1usize, 4] {
        for (p, precision) in [("f64", Precision::F64), ("mixed", Precision::Mixed)] {
            let opts = scan_options(precision, threads);
            let sym = Symbolic::new(&a, &opts).unwrap();
            samples(&name, &format!("factor_{p}_x{threads}"), reps, || sym.factor(&a).unwrap());
            let mut lu = sym.factor(&a).unwrap();
            samples(&name, &format!("refactor_{p}_x{threads}"), reps, || lu.refactor(&a).unwrap());
            samples(&name, &format!("solve1_{p}_x{threads}"), reps, || {
                let mut x = ones.clone();
                lu.solve(&mut x).unwrap();
                x
            });
            samples(&name, &format!("solve32_{p}_x{threads}"), reps, || {
                let mut x = b32.clone();
                lu.solve(&mut x).unwrap();
                x
            });
        }
        let opts = scan_options(Precision::F64, threads);
        // a new cache each run: the first call for a matrix (GMRES, or a factorization)
        samples(&name, &format!("once_first_x{threads}"), reps, || {
            let cache = Cache::new();
            let mut x = ones.clone();
            cache.solve_once(&a, &mut x, &opts, false).unwrap();
            cache
        });
        // a matrix whose factors the cache keeps
        let cache = Cache::new();
        for _ in 0..2 {
            cache.solve_once(&a, &mut ones.clone(), &opts, false).unwrap();
        }
        samples(&name, &format!("once_cached_x{threads}"), reps, || {
            let mut x = ones.clone();
            assert_eq!(cache.solve_once(&a, &mut x, &opts, false).unwrap(), SolvedBy::KeptFactors);
            x
        });
        drop(cache);
        let mut plan = GmresPlan::new(&a, false, Preconditioner::Auto).unwrap();
        plan.set_threads(threads);
        plan.set_check_finite(check_finite());
        samples(&name, &format!("values_x{threads}"), reps, || {
            let mut x = vec![0f64; n];
            plan.solve_values(a.values(), &ones, &mut x, 1e-15, restart, 150).unwrap()
        });
    }
}
