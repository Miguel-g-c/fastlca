//! Who owns the threads of the solver, seen from the threads of the process (macOS:
//! `ps -M`, Linux: /proc/self/status; elsewhere the tests are ignored). In a file of
//! their own and one at a time, so that no other test starts threads beside them.
//!
//! With an OpenMP build of OpenBLAS (Homebrew's) the count says nothing about the solver:
//! the solver leaves such a build alone, and each worker that calls it gets an OpenMP
//! team of its own. The tests return early there.
#![cfg(feature = "internals")]

mod common;

use fastlca_solver::{Cache, CacheConfig, Gmres, Options, Precision, SolvedBy, Symbolic};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The tests count the threads of the process: one at a time.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// Threads of this process, where the system says.
fn threads_now() -> Option<usize> {
    if cfg!(target_os = "linux") {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        status.lines().find_map(|l| l.strip_prefix("Threads:")).and_then(|v| v.trim().parse().ok())
    } else if cfg!(target_os = "macos") {
        let out = std::process::Command::new("ps")
            .args(["-M", "-p", &std::process::id().to_string()])
            .output()
            .ok()?;
        // a header, then one line per thread
        Some(String::from_utf8_lossy(&out.stdout).lines().count().checked_sub(1)?)
    } else {
        None
    }
}

/// True when the BLAS may start threads from the solver's threads: an OpenBLAS the solver
/// found no control for (an OpenMP build).
fn the_blas_starts_threads_of_its_own() -> bool {
    let uncontrolled = env!("FASTLCA_BLAS_KIND") == "openblas"
        && fastlca_solver::internals::blas_threads::control_interface() == "none";
    if uncontrolled {
        eprintln!(
            "an OpenBLAS without thread control: the threads of the process are not only the solver's"
        );
    }
    uncontrolled
}

/// Waits up to 10 s for the process to have `want` threads: the threads of a pool end
/// shortly after its last handle is dropped, not at once.
fn settles(want: usize, what: &str) {
    let start = Instant::now();
    loop {
        let now = threads_now().unwrap();
        if now == want {
            return;
        }
        if start.elapsed() > Duration::from_secs(10) {
            panic!("{what}: {now} threads, expected {want}");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
#[cfg_attr(
    not(any(target_os = "linux", target_os = "macos")),
    ignore = "counts the threads through ps or /proc"
)]
fn threads_belong_to_the_symbolic_and_end_with_its_last_handle() {
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    if the_blas_starts_threads_of_its_own() {
        return;
    }
    let a = common::eco(4000, 7);
    let n = a.n();
    let mut batch = vec![1f64; n * 1024];
    // one thread: the work runs on the calling thread
    let one = Symbolic::new(&a, &Options::new(Precision::F64)).unwrap();
    let lu = one.factor(&a).unwrap();
    lu.solve(&mut batch).unwrap();
    let base = threads_now().unwrap();
    let mut lu = one.factor(&a).unwrap();
    lu.refactor(&a).unwrap();
    lu.solve(&mut batch).unwrap();
    settles(base, "a factorization with one thread");

    let four = Symbolic::new(&a, &Options::new(Precision::F64).threads(4)).unwrap();
    let lu4 = four.factor(&a).unwrap();
    settles(base + 4, "a factorization with 4 threads");
    // the same count: the same threads
    let mixed = four.with_options(Options::new(Precision::Mixed).threads(4)).unwrap();
    let lu4m = mixed.factor(&a).unwrap();
    lu4m.solve(&mut batch).unwrap();
    settles(base + 4, "a second Symbolic with 4 threads from with_options");
    // another count: other threads, which end with the last handle
    let two = four.with_options(Options::new(Precision::F64).threads(2)).unwrap();
    let lu2 = two.factor(&a).unwrap();
    settles(base + 6, "a Symbolic with 2 threads from with_options");
    drop((two, lu2));
    settles(base + 4, "the 2-thread Symbolic and its factorization dropped");
    // the factorizations keep the threads after their Symbolics are gone
    drop((four, mixed));
    lu4.solve(&mut batch).unwrap();
    settles(base + 4, "the Symbolics dropped, their factorizations kept");
    drop((lu4, lu4m));
    settles(base, "every handle of the 4-thread Symbolic dropped");
}

#[test]
#[cfg_attr(
    not(any(target_os = "linux", target_os = "macos")),
    ignore = "counts the threads through ps or /proc"
)]
fn a_cache_shares_one_pool_per_thread_count_and_two_caches_share_nothing() {
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    if the_blas_starts_threads_of_its_own() {
        return;
    }
    let (a, b) = (common::eco(4000, 7), common::eco(3000, 81));
    // one thread first: whatever the process starts on its first factorization
    Symbolic::new(&a, &Options::new(Precision::F64)).unwrap().factor(&a).unwrap();
    let base = threads_now().unwrap();
    let four = Options::new(Precision::F64).threads(4);
    let config = CacheConfig::new().gmres(Gmres::Off);
    let cache = Cache::with_config(config);
    let (sa, hit) = cache.analyze(&a, &four).unwrap();
    assert!(!hit);
    let lua = sa.factor(&a).unwrap();
    settles(base + 4, "a pattern analyzed by a cache with 4 threads");
    // a second pattern, and the first with other options of the same count
    let (sb, _) = cache.analyze(&b, &four).unwrap();
    let lub = sb.factor(&b).unwrap();
    let (sm, hit) = cache.analyze(&a, &Options::new(Precision::Mixed).threads(4)).unwrap();
    assert!(hit);
    let lum = sm.factor(&a).unwrap();
    let mut x = vec![1f64; a.n()];
    assert_eq!(cache.solve_once(&a, &mut x, &four, false).unwrap(), SolvedBy::NewFactorization);
    let mut x = vec![1f64; a.n()];
    assert_eq!(cache.solve_once(&a, &mut x, &four, false).unwrap(), SolvedBy::KeptFactors);
    settles(base + 4, "two patterns of one cache with 4 threads");

    // another cache: neither its analyses, nor its factors, nor its threads are the first's
    let other = Cache::with_config(config);
    let (so, hit) = other.analyze(&a, &four).unwrap();
    assert!(!hit, "a pattern of the first cache is a hit in the second");
    let mut x = vec![1f64; a.n()];
    assert_eq!(
        other.solve_once(&a, &mut x, &four, false).unwrap(),
        SolvedBy::NewFactorization,
        "the second cache solved with the first's factors"
    );
    let luo = so.factor(&a).unwrap();
    settles(base + 8, "a second cache with 4 threads");
    // a factorization outlives its cache and its Symbolic, with their threads
    drop((other, so));
    let mut batch = vec![1f64; a.n() * 1024];
    luo.solve(&mut batch).unwrap();
    settles(base + 8, "the second cache dropped, a factorization it made kept");
    drop(luo);
    settles(base + 4, "the last factorization of the second cache dropped");
    cache.clear();
    drop((sa, sb, sm, lua, lub, lum));
    settles(base, "the first cache cleared and what it made dropped");
}

/// One set of threads per count a cache was asked for, however many counts: a pattern
/// factorized with 2 threads, hits with 3, 4, 5 and 6 (no work split, no threads), and a
/// second factorization with 2 uses the first 2 threads. (A cache that kept the pools of
/// its last 4 counts only would drop the pool of 2 from its list while the kept analysis
/// still held it, and the second factorization would start 2 more threads.)
#[test]
#[cfg_attr(
    not(any(target_os = "linux", target_os = "macos")),
    ignore = "counts the threads through ps or /proc"
)]
fn a_cache_keeps_the_threads_of_every_count_it_was_asked_for() {
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    if the_blas_starts_threads_of_its_own() {
        return;
    }
    let a = common::eco(4000, 7);
    Symbolic::new(&a, &Options::new(Precision::F64)).unwrap().factor(&a).unwrap();
    let base = threads_now().unwrap();
    let cache = Cache::with_config(CacheConfig::new().gmres(Gmres::Off));
    let o = |t: usize| Options::new(Precision::F64).threads(t);
    {
        let (s, hit) = cache.analyze(&a, &o(2)).unwrap();
        assert!(!hit);
        s.factor(&a).unwrap();
    }
    settles(base + 2, "a 2-thread factorization through the cache");
    for t in 3..=6 {
        let (_s, hit) = cache.analyze(&a, &o(t)).unwrap();
        assert!(hit);
    }
    settles(base + 2, "hits with 3, 4, 5 and 6 threads");
    let (s, hit) = cache.analyze(&a, &o(2)).unwrap();
    assert!(hit);
    let lu = s.factor(&a).unwrap();
    settles(base + 2, "a second 2-thread factorization through the cache");
    drop((s, lu));
    cache.clear();
    settles(base, "the cache cleared and what it made dropped");
}

/// A cache whose analyses run on 4 threads and everything else on 1: a matrix whose
/// analysis splits (2.3 million entries) starts the 4, which the cache keeps idle until
/// it is cleared; its factorization and solves start none.
#[test]
#[cfg_attr(
    not(any(target_os = "linux", target_os = "macos")),
    ignore = "counts the threads through ps or /proc"
)]
fn a_cache_keeps_the_threads_of_its_analyses() {
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    if the_blas_starts_threads_of_its_own() {
        return;
    }
    let a = fastlca_test_matrices::dense(1600, 0.9, 61);
    Symbolic::new(&a, &Options::new(Precision::F64)).unwrap().factor(&a).unwrap();
    let base = threads_now().unwrap();
    let cache = Cache::with_config(CacheConfig::new().gmres(Gmres::Off).analysis_threads(4));
    let (sym, _) = cache.analyze(&a, &Options::new(Precision::F64)).unwrap();
    settles(base + 4, "an analysis on the cache's 4 threads");
    let lu = sym.factor(&a).unwrap();
    lu.solve(&mut vec![1f64; a.n() * 1024]).unwrap();
    settles(base + 4, "a factorization and a batch with 1 thread");
    drop((sym, lu));
    settles(base + 4, "what the cache made dropped: the cache keeps its threads");
    cache.clear();
    settles(base, "the cache cleared");
}
