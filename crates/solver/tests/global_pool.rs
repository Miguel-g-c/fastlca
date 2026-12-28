//! No work of the solver reaches rayon's global pool: what runs in parallel runs on the
//! threads of a `Symbolic` or of a `Cache`, and with one thread on the calling thread.
//!
//! A process of its own (this file has one test). The global pool is made first, with
//! threads that never take work: rayon sets them ready, then they park forever in the
//! start handler. Anything sent to the global pool then waits forever. Each step runs on
//! a helper thread, and a step that does not finish in time fails the test.

mod common;

use common::weak_block;
use fastlca_solver::iterative::GmresPlan;
use fastlca_solver::{Cache, Csc, Options, Precision, Symbolic};
use fastlca_test_matrices as test_matrices;
use std::sync::mpsc;
use std::time::Duration;

/// How long a step may take (a debug build factorizes dense(1600) in a few seconds).
const STEP: Duration = Duration::from_secs(120);

/// The global pool, with two threads that never run a job.
fn global_pool_that_never_works() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .start_handler(|_| {
            loop {
                std::thread::park();
            }
        })
        .build_global()
        .expect("nothing made the global pool before this test");
}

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
            Err(mpsc::RecvTimeoutError::Timeout) => panic!(
                "{what}: the step after {last} did not end in {STEP:?}: work reached rayon's global pool"
            ),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                panic!("{what}: the step after {last} panicked")
            }
        }
    }
}

fn moved(a: &Csc) -> Csc {
    let mut m = a.clone();
    m.values_mut().iter_mut().step_by(5).for_each(|v| *v *= 1.01);
    m
}

/// Everything a program does with one matrix: analysis, factorization, refactorization,
/// solves of every kind, one-shot solves through a cache, and GMRES preconditioned by
/// the factors of the matrix before a perturbation.
fn everything(a: Csc, prec: Precision, threads: usize, done: &dyn Fn(&str)) {
    let n = a.n();
    let m = moved(&a);
    let opts = Options::new(prec).threads(threads);
    let sym = Symbolic::new(&a, &opts).unwrap();
    done("the analysis");
    let mut lu = sym.factor(&a).unwrap();
    done("the factorization");
    lu.refactor(&m).unwrap();
    lu.refactor(&a).unwrap();
    done("the refactorization");
    let mut b = vec![1f64; n];
    lu.solve(&mut b).unwrap();
    let mut b = vec![1f64; n];
    lu.solve_transposed(&mut b).unwrap();
    let mut b = vec![1f64; n * 8];
    lu.solve_with_full_check(&mut b).unwrap();
    let mut b = vec![1f64; n];
    lu.solve_without_check(&mut b).unwrap();
    done("the solves of one and of eight columns");
    // a batch that is split over the threads
    for transpose in [false, true] {
        let mut b = vec![1f64; n * 1024];
        common::solve(&lu, &mut b, transpose).unwrap();
    }
    done("the batches of 1024 columns");
    let cache = Cache::new();
    for mat in [&a, &a, &a, &m] {
        let mut b = vec![1f64; n];
        cache.solve_once(mat, &mut b, &opts, false).unwrap();
    }
    let mut b = vec![1f64; n];
    cache.solve_once(&m, &mut b, &opts, true).unwrap();
    done("the one-shot solves");
    let b = vec![1f64; n];
    let mut x = b.clone();
    lu.solve_perturbed(&m, &b, &mut x, 1e-12, 60).unwrap();
    let mut xs = vec![b.clone(); 2];
    lu.solve_perturbed_batch(&[m.clone(), moved(&m)], &b, &mut xs, 1e-12, 80).unwrap();
    done("GMRES on a perturbed matrix");
    let mut plan =
        GmresPlan::new(&a, false, fastlca_solver::iterative::Preconditioner::Auto).unwrap();
    plan.set_threads(threads);
    let mut x = vec![0f64; n];
    let _ = plan.solve(&a, &b, &mut x, 1e-12, 60, 200).unwrap();
    done("a GMRES plan");
}

/// Solves that need a rescue: single columns in both directions (three in a row make the
/// rescue where later solves start), a batch, and the same after a refactorization.
fn rescued(a: Csc, prec: Precision, threads: usize, done: &dyn Fn(&str)) {
    let n = a.n();
    let mut lu =
        Symbolic::new(&a, &Options::new(prec).threads(threads)).unwrap().factor(&a).unwrap();
    for round in 0..2 {
        for transpose in [false, true] {
            for q in 0..4 {
                let mut b = vec![0f64; n];
                b[(q * 37) % 300] = 1.0;
                common::solve(&lu, &mut b, transpose).unwrap();
            }
            let mut b = vec![1f64; n * 8];
            common::solve(&lu, &mut b, transpose).unwrap();
        }
        assert!(lu.info().contains("rows-matched"), "no rescue: {}", lu.info());
        done(if round == 0 { "the solves" } else { "the solves after a refactorization" });
        lu.refactor(&a).unwrap();
    }
}

#[test]
fn no_work_reaches_rayons_global_pool() {
    global_pool_that_never_works();
    // a dense block (the near-dense analysis, the assembly of its front on the threads,
    // products with the block, GMRES products split in parts), and a supply chain whose
    // root front gets the updates of 204 children on the threads
    let matrices = [
        ("dense(1600)", test_matrices::dense(1600, 0.9, 61)),
        ("eco(8000)", test_matrices::eco(8000, 3, &test_matrices::EcoParams::default())),
    ];
    // a cache whose analyses run on 4 threads and everything else on 1
    run("dense(1600), analyses of a cache on 4 threads", |done| {
        let a = test_matrices::dense(1600, 0.9, 61);
        let cache = Cache::with_config(fastlca_solver::CacheConfig::new().analysis_threads(4));
        let opts = Options::new(Precision::Mixed);
        let (sym, _) = cache.analyze(&a, &opts).unwrap();
        sym.factor(&a).unwrap().solve(&mut vec![1f64; a.n() * 8]).unwrap();
        done("the analysis and a factorization");
        for _ in 0..2 {
            cache.solve_once(&moved(&a), &mut vec![1f64; a.n()], &opts, false).unwrap();
        }
        done("the one-shot solves");
    });
    for threads in [1usize, 4] {
        for prec in [Precision::F64, Precision::Mixed] {
            run(&format!("weak block, {prec:?}, {threads} threads"), move |done| {
                rescued(weak_block(300, 200), prec, threads, done)
            });
        }
    }
    for (name, a) in &matrices {
        for threads in [1usize, 4] {
            for prec in [Precision::F64, Precision::Mixed] {
                let a = a.clone();
                run(&format!("{name}, {prec:?}, {threads} threads"), move |done| {
                    everything(a, prec, threads, done)
                });
            }
        }
        // two thread counts at once
        let (a1, a4) = (a.clone(), a.clone());
        run(&format!("{name}, 1 and 4 threads at once"), move |done| {
            std::thread::scope(|s| {
                s.spawn(|| everything(a1, Precision::Mixed, 1, &|_| {}));
                s.spawn(|| everything(a4, Precision::Mixed, 4, &|_| {}));
            });
            done("both");
        });
    }
}
