//! Thread counts at the edges: 0 is every core of the machine, and a count above
//! `Options::MAX_THREADS` is that many, everywhere a count is used. The tests here start at most
//! one thread per core, or 4. `src/threads.rs` tests that every pool keeps to the limit.

use fastlca_solver::iterative::GmresPlan;
use fastlca_solver::{Cache, Options, Precision, SolvedBy, Symbolic};
use fastlca_test_matrices as test_matrices;
use std::sync::mpsc;
use std::time::Duration;

const EDGES: [usize; 5] = [0, 1, Options::MAX_THREADS + 1, usize::MAX, 1 << 40];

/// `f` on a helper thread, which must end within `limit`.
fn within(what: &str, limit: Duration, f: impl FnOnce() + Send + 'static) {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        f();
        tx.send(()).unwrap();
    });
    match rx.recv_timeout(limit) {
        Ok(()) => {}
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("{what}: did not end in {limit:?}"),
        Err(mpsc::RecvTimeoutError::Disconnected) => panic!("{what}: panicked"),
    }
}

#[test]
fn the_count_a_setting_stands_for() {
    assert_eq!(Options::MAX_THREADS, 1024);
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get()).min(1024);
    let counts: Vec<usize> = EDGES.iter().map(|&t| Options::resolve_thread_count(t)).collect();
    assert_eq!(counts, [cores, 1, 1024, 1024, 1024]);
    assert_eq!(Options::resolve_thread_count(7), 7);
}

/// The options of an analysis report the count the setting stands for, whether it was
/// made by `Symbolic::new`, by a cache or by `with_options`: 0 is the core count there
/// too, and 2⁴⁰ is 1024.
#[test]
fn the_options_of_an_analysis_report_the_count_it_runs_on() {
    let a = test_matrices::eco(300, 7, &test_matrices::EcoParams::default());
    let cache = Cache::new();
    for t in EDGES {
        let opts = Options::new(Precision::F64).threads(t);
        let count = Options::resolve_thread_count(t);
        let made = Symbolic::new(&a, &opts).unwrap();
        let cached = cache.analyze(&a, &opts).unwrap().0;
        let other = made.with_options(Options::new(Precision::Mixed).threads(t)).unwrap();
        for (how, sym) in
            [("Symbolic::new", &made), ("Cache::analyze", &cached), ("with_options", &other)]
        {
            assert_eq!(sym.options().threads, count, "{t} threads through {how}");
        }
    }
}

/// Everything that takes a thread count, with every core and with one. The cache takes 0 and the core
/// count for the same options.
#[test]
fn every_core_and_one_thread() {
    for t in [0, 1] {
        let a = test_matrices::eco(1000, 7, &test_matrices::EcoParams::default());
        let n = a.n();
        let opts = Options::new(Precision::Mixed).threads(t);
        let sym = Symbolic::new(&a, &opts).unwrap();
        let mut lu = sym.factor(&a).unwrap();
        lu.refactor(&a).unwrap();
        lu.solve(&mut vec![1f64; n]).unwrap();
        lu.solve_transposed(&mut vec![1f64; n * 8]).unwrap();
        let same = sym
            .with_options(Options::new(Precision::F64).threads(Options::resolve_thread_count(t)))
            .unwrap();
        drop(same.factor(&a).unwrap());
        // the one-shot path: GMRES, then a factorization that is kept, then the kept
        // factors for the options with the count the setting stands for
        let cache = Cache::new();
        let via: Vec<SolvedBy> = [opts, opts, opts.threads(Options::resolve_thread_count(t))]
            .iter()
            .map(|o| cache.solve_once(&a, &mut vec![1f64; n], o, false).unwrap())
            .collect();
        assert_eq!(
            via,
            [SolvedBy::Gmres, SolvedBy::NewFactorization, SolvedBy::KeptFactors],
            "{t} threads"
        );
        let mut plan =
            GmresPlan::new(&a, false, fastlca_solver::iterative::Preconditioner::Auto).unwrap();
        plan.set_threads(t);
        assert!(
            plan.solve(&a, &vec![1f64; n], &mut vec![0f64; n], 1e-12, 60, 200).unwrap().converged
        );
    }
}

/// `CacheConfig::analysis_threads`: the analyses of a cache on 4 threads, everything else
/// on the options' 1, on a matrix whose analysis splits (2.3 million entries), through
/// `symbolic` and through `solve_once`: the bits of a cache without it.
#[test]
fn analyses_on_other_threads_give_the_same_bits() {
    use fastlca_solver::{CacheConfig, Gmres};
    within(
        "analysis_threads(4) on dense(1600)",
        Duration::from_secs(if cfg!(debug_assertions) { 600 } else { 60 }),
        || {
            let a = test_matrices::dense(1600, 0.9, 61);
            let n = a.n();
            let answers = |config: CacheConfig, prec: Precision| {
                let opts = Options::new(prec);
                let cache = Cache::with_config(config.gmres(Gmres::Off));
                let (sym, hit) = cache.analyze(&a, &opts).unwrap();
                assert!(!hit && sym.options().threads == 1);
                let lu = sym.factor(&a).unwrap();
                let mut b: Vec<f64> =
                    (0..n * 8).map(|i| if i % 97 == (i / n) % 97 { 1.0 } else { 0.0 }).collect();
                lu.solve(&mut b).unwrap();
                // a new cache: its one-shot solve analyzes and factorizes
                let mut x = vec![1f64; n];
                assert_eq!(
                    Cache::with_config(config.gmres(Gmres::Off))
                        .solve_once(&a, &mut x, &opts, true)
                        .unwrap(),
                    SolvedBy::NewFactorization
                );
                b.extend(x);
                b.iter().map(|v| v.to_bits()).collect::<Vec<u64>>()
            };
            for prec in [Precision::F64, Precision::Mixed] {
                assert!(
                    answers(CacheConfig::new(), prec)
                        == answers(CacheConfig::new().analysis_threads(4), prec),
                    "{prec:?}"
                );
            }
        },
    );
}
