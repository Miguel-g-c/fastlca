//! The solver called from the threads of another rayon pool: a program that runs its own
//! parallel loop and calls the solver in it. Such a call waits like a plain blocking
//! call; no thread inside it runs the caller's jobs. (rayon has a thread of one pool that
//! waits for another pool run its own pool's jobs meanwhile. One of those could enter the
//! solver again on the same thread, inside the initialization of a `OnceLock` that thread
//! is running, and wait on itself forever.)
//!
//! Each step runs on a helper thread with a watchdog: a step that does not end in time
//! fails the test instead of hanging it.

use fastlca_solver::{Cache, Csc, Factorization, Options, Precision, Symbolic};
use fastlca_test_matrices as test_matrices;
use rayon::prelude::*;
use std::sync::mpsc;
use std::time::Duration;

/// How long a step may take. A deadlock never ends, so this only has to be longer than a slow
/// machine needs: a step took up to 5 s in a release build on a machine of the continuous
/// integration, and three times as long on a bad day.
const STEP: Duration = Duration::from_secs(120);

/// Runs `steps` on a helper thread; each step reports when it is done.
fn run(what: &str, steps: impl FnOnce(&dyn Fn(&str)) + Send + 'static) {
    let (tx, rx) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        let done = |step: &str| tx.send(step.to_string()).unwrap();
        steps(&done);
        done("end");
    });
    let mut last = "the start".to_string();
    loop {
        match rx.recv_timeout(STEP) {
            Ok(step) if step == "end" => return,
            Ok(step) => last = step,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                panic!("{what}: the step after {last} did not end in {STEP:?}")
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                panic!("{what}: the step after {last} panicked")
            }
        }
    }
}

/// 16 jobs on the host's pool of 2 threads, each calling `f` with its number.
fn on_host(host: &rayon::ThreadPool, f: impl Fn(usize) + Sync + Send) {
    host.install(|| (0..16usize).into_par_iter().for_each(&f));
}

/// `k` columns, each with ones on a few rows that depend on `seed`.
fn columns(n: usize, k: usize, seed: usize) -> Vec<f64> {
    let mut b = vec![0f64; n * k];
    for c in 0..k {
        for r in 0..3 {
            b[c * n + (seed * 131 + c * 17 + r * 7919) % n] = 1.0;
        }
    }
    b
}

/// A dense block (an input-output table of 1600 rows, whose analysis and factorization
/// split work over the threads) next to a block whose diagonal is too weak for diagonal
/// pivots: solves that reach it need a rescue, made on first need.
fn dense_and_weak() -> Csc {
    let d = test_matrices::dense(1600, 0.9, 61);
    let (nd, nw) = (d.n(), 120usize);
    let mut t = Vec::with_capacity(d.nnz() + 8 * nw);
    for j in 0..nd {
        for p in d.colptr()[j]..d.colptr()[j + 1] {
            t.push((d.rowidx()[p], j, d.values()[p]));
        }
    }
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut e = std::collections::BTreeMap::new();
    for j in 0..nw {
        for _ in 0..6 {
            e.insert((j, (rnd() % nw as u64) as usize), (rnd() % 1_000_000) as f64 / 1e6 + 1e-3);
        }
        e.insert((j, (j + 1) % nw), 1.0);
    }
    for j in 0..nw {
        e.insert((j, j), 1e-7);
    }
    t.extend(e.into_iter().map(|((j, i), v)| (nd + i, nd + j, v)));
    Csc::from_triplets(nd + nw, t)
}

/// Everything a program does with one matrix, from the jobs of a host's pool: analysis,
/// factorization, refactorization, solves of one, of eight (which make the f64 factors of
/// a mixed-precision dense block on first need) and of 1024 columns (split over the
/// solver's threads) in both directions on one shared factorization, and one-shot solves
/// through one shared cache.
fn everything(a: Csc, prec: Precision, done: &dyn Fn(&str)) {
    let host = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    let n = a.n();
    let opts = Options::new(prec).threads(4);
    on_host(&host, |_| drop(Symbolic::new(&a, &opts).unwrap()));
    done("the analyses");
    let sym = Symbolic::new(&a, &opts).unwrap();
    on_host(&host, |_| drop(sym.factor(&a).unwrap()));
    done("the factorizations");
    on_host(&host, |i| {
        let mut lu = sym.factor(&a).unwrap();
        let mut m = a.clone();
        m.values_mut().iter_mut().skip(i % 5).step_by(5).for_each(|v| *v *= 1.01);
        lu.refactor(&m).unwrap();
    });
    done("the refactorizations");
    for transpose in [false, true] {
        let lu = sym.factor(&a).unwrap();
        let solve = |lu: &Factorization, b: &mut [f64]| {
            if transpose { lu.solve_transposed(b) } else { lu.solve(b) }
        };
        on_host(&host, |i| solve(&lu, &mut columns(n, 1, i)).unwrap());
        on_host(&host, |i| solve(&lu, &mut columns(n, 8, i)).unwrap());
        on_host(&host, |i| {
            if i < 4 {
                solve(&lu, &mut columns(n, 1024, i)).unwrap()
            }
        });
    }
    done("the solves");
    let cache = Cache::new();
    on_host(&host, |i| {
        let mut b = columns(n, 1, i);
        cache.solve_once(&a, &mut b, &opts, i % 2 == 1).unwrap();
    });
    done("the one-shot solves");
}

/// 16 jobs solving 8 columns each on a fresh mixed-precision factorization of a dense
/// block with 4 threads. The first solve makes the f64 factors in a `OnceLock`. If the
/// host thread doing so ran another job while it waited for the solver's threads, that
/// job would ask for the same factors, and the thread would wait on itself.
#[test]
fn the_f64_factors_made_on_first_need_from_another_pool() {
    let a = test_matrices::dense(1600, 0.9, 61);
    run("dense(1600), mixed, 4 threads, solves of 8 columns from a host pool", move |done| {
        let host = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let sym = Symbolic::new(&a, &Options::new(Precision::Mixed).threads(4)).unwrap();
        for round in 0..5 {
            let lu = sym.factor(&a).unwrap();
            on_host(&host, |i| lu.solve(&mut columns(a.n(), 8, i)).unwrap());
            done(&format!("round {round}"));
        }
    });
}

#[test]
fn every_call_from_another_pool() {
    for prec in [Precision::F64, Precision::Mixed] {
        let a = test_matrices::dense(1600, 0.9, 61);
        run(&format!("dense(1600), {prec:?}"), move |done| everything(a, prec, done));
        let a = test_matrices::eco(8000, 3, &test_matrices::EcoParams::default());
        run(&format!("eco(8000), {prec:?}"), move |done| everything(a, prec, done));
    }
}

/// A rescue made on first need, from the jobs of a host's pool: the analysis and the
/// factorization of the rescue split work over the solver's threads.
#[test]
fn a_rescue_made_from_another_pool() {
    let a = dense_and_weak();
    run("a dense block and a weak one, F64, 4 threads", move |done| {
        let host = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let n = a.n();
        let lu = Symbolic::new(&a, &Options::new(Precision::F64).threads(4))
            .unwrap()
            .factor(&a)
            .unwrap();
        // demands on the weak block, which reach the dense one through nothing: every
        // solve needs the rescue
        on_host(&host, |i| {
            let mut b = vec![0f64; n];
            b[1600 + (i * 7) % 120] = 1.0;
            lu.solve(&mut b).unwrap();
        });
        assert!(
            lu.info().contains("rows-matched") || lu.info().contains("threshold-pivoting"),
            "no rescue: {}",
            lu.info()
        );
        done("the rescue");
    });
}

/// The same inside the solver's own pool: two batches at once on one fresh mixed
/// factorization with 4 threads, each split in parts of 256 columns. The parts that reach
/// the cyclic core want its f64 factors, made on first need; the others end at once, and
/// their threads take work from the thread making the factors. The factors are made on
/// threads of their own: on the factorization's pool, that thread, waiting for its work,
/// could take a part of the other batch, which wants the same factors, and wait on
/// itself. Such a hang shows within 4 rounds; the test runs 20.
#[test]
fn the_f64_factors_made_on_first_need_inside_two_batches() {
    let a = test_matrices::eco(8000, 3, &test_matrices::EcoParams::default());
    run("eco(8000), mixed, 4 threads, two batches at once", move |done| {
        let n = a.n();
        // transposed solves: a unit demand on a product nothing in the core uses reaches
        // that product only; the ones of most reach every product
        let probe = Symbolic::new(&a, &Options::new(Precision::F64)).unwrap().factor(&a).unwrap();
        let reach = |j: usize| {
            let mut b = vec![0f64; n];
            b[j] = 1.0;
            probe.solve_transposed(&mut b).unwrap();
            b.iter().filter(|v| **v != 0.0).count()
        };
        let mut by: Vec<(usize, usize)> = (0..n).map(|j| (reach(j), j)).collect();
        by.sort_unstable();
        let (free, core): (Vec<usize>, Vec<usize>) =
            (by[..64].iter().map(|p| p.1).collect(), by[n - 64..].iter().map(|p| p.1).collect());
        assert!(by[63].0 == 1 && by[n - 64].0 == n, "the columns are not what the test needs");
        let sym = Symbolic::new(&a, &Options::new(Precision::Mixed).threads(4)).unwrap();
        let mut lu = sym.factor(&a).unwrap();
        for round in 0..20 {
            lu.refactor(&a).unwrap();
            let lu = &lu;
            std::thread::scope(|s| {
                for user in 0..2 {
                    let (core, free) = (&core, &free);
                    s.spawn(move || {
                        let k = 1024;
                        let mut b = vec![0f64; n * k];
                        for c in 0..k {
                            let pick = if (c / 256 + round + user) % 2 == 0 { core } else { free };
                            b[c * n + pick[c % 64]] = 1.0;
                        }
                        lu.solve_transposed(&mut b).unwrap();
                    });
                }
            });
            done(&format!("round {round}"));
        }
    });
}

thread_local! {
    /// set while this thread is inside a call of the solver
    static INSIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The rule itself, without waiting for a hang: on a host pool of one thread, whose
/// pending jobs wait in that thread's own queue, no job starts while the thread is
/// inside a call of the solver (an analysis, a factorization and a one-shot solve by
/// GMRES, each splitting work over 4 threads).
#[test]
fn a_call_from_another_pool_runs_none_of_its_jobs() {
    let a = test_matrices::dense(1600, 0.9, 61);
    let opts = Options::new(Precision::F64).threads(4);
    let host = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let nested = host.install(|| {
        (0..4usize)
            .into_par_iter()
            .map(|i| {
                let nested = INSIDE.with(|c| c.replace(true));
                let sym = Symbolic::new(&a, &opts).unwrap();
                drop(sym.factor(&a).unwrap());
                let mut b = columns(a.n(), 1, i);
                Cache::new().solve_once(&a, &mut b, &opts, false).unwrap();
                INSIDE.with(|c| c.set(false));
                nested
            })
            .filter(|&nested| nested)
            .count()
    });
    assert_eq!(
        nested, 0,
        "{nested} jobs of the host started inside a call of the solver on the same thread"
    );
}

/// A cache whose analyses run on 4 threads and everything else on 1, from the jobs of a
/// host's pool: the analyses of a matrix that splits them, and one-shot solves.
#[test]
fn analyses_of_a_cache_from_another_pool() {
    let a = test_matrices::dense(1600, 0.9, 61);
    run("dense(1600), analyses of a cache on 4 threads, from a host pool", move |done| {
        let host = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let opts = Options::new(Precision::Mixed);
        on_host(&host, |_| {
            let cache = Cache::with_config(fastlca_solver::CacheConfig::new().analysis_threads(4));
            let (sym, _) = cache.analyze(&a, &opts).unwrap();
            drop(sym);
            for _ in 0..2 {
                cache.solve_once(&a, &mut columns(a.n(), 1, 3), &opts, false).unwrap();
            }
        });
        done("the analyses and the one-shot solves");
    });
}
