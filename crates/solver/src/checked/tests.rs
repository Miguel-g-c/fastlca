//! Unit tests of the check and of the rescues behind it.

use super::*;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::{OnceLock, mpsc};
use std::time::Duration;

/// How long one case may take (well under a second in a release build).
const LIMIT: Duration =
    if cfg!(debug_assertions) { Duration::from_secs(120) } else { Duration::from_secs(10) };

/// A factorization whose factors are slightly wrong in a way the probe cannot see: they
/// are those of `x_r - 0.3 x_p - 0.3 x_q`, and the matrix the check holds has 1e-7 more
/// for p and 1e-7 less for q. A demand of one unit of everything (the probe) gets the
/// right answer, a demand of p alone does not. `dense` rows are all linked with each other.
/// Returns the matrix of the check, the factorization and p.
fn wrong_where_the_probe_is_blind(dense: usize) -> (Csc, CheckedFactorization, usize) {
    let n = dense + 100;
    let (r, p, q) = (dense, dense + 1, dense + 2);
    let mut t: Vec<(usize, usize, f64)> = (0..n).map(|i| (i, i, 1.0)).collect();
    for j in 0..dense {
        t.extend((0..dense).filter(|&i| i != j).map(|i| (i, j, -0.5 / dense as f64)));
    }
    t.extend([(r, p, -0.3), (r, q, -0.3)]);
    let a = Csc::from_triplets(n, t);
    let mut lu = CheckedFactorization::new(
        Arc::new(Analysis::new(&a, true, &Threads::one()).unwrap()),
        &Options::new(Precision::F64),
        &Threads::one(),
        a.values(),
    )
    .unwrap();
    let mut held = a.clone();
    for (j, more) in [(p, -1e-7), (q, 1e-7)] {
        let at = (a.colptr()[j]..a.colptr()[j + 1]).find(|&k| a.rowidx()[k] == r).unwrap();
        held.values_mut()[at] += more;
    }
    lu.values.copy_from_slice(held.values());
    (held, lu, p)
}

/// Solves unit demands of the given rows and returns the largest backward error.
fn worst_of(a: &Csc, lu: &CheckedFactorization, demands: &[usize]) -> f64 {
    let n = a.n();
    let mut b = vec![0f64; n * demands.len()];
    demands.iter().enumerate().for_each(|(c, &row)| b[c * n + row] = 1.0);
    let mut x = b.clone();
    lu.solve(&mut x, false, CheckColumns::Sampled).unwrap();
    let mut r = vec![0f64; n];
    (0..demands.len())
        .map(|c| {
            let column = c * n..(c + 1) * n;
            a.componentwise_backward_error(&x[column.clone()], &b[column], &mut r, false)
        })
        .fold(0.0, f64::max)
}

/// One solve that misses the tolerance by a factor of a thousand is repaired.
#[test]
fn a_solve_above_the_tolerance_is_repaired() {
    let (a, lu, p) = wrong_where_the_probe_is_blind(0);
    let mut unchecked = vec![0f64; a.n()];
    unchecked[p] = 1.0;
    let b = unchecked.clone();
    lu.solve(&mut unchecked, false, CheckColumns::None).unwrap();
    let e = a.componentwise_backward_error(&unchecked, &b, &mut vec![0f64; a.n()], false);
    assert!(e > 1e-8 && e < 1e-6, "the factors are wrong by {e:e}");
    assert!(worst_of(&a, &lu, &[p]) <= DEFAULT_TOLERANCE);
}

/// In a sampled batch the 17th column is one of those checked. When it fails, every
/// column of that batch is repaired, and so is every column of the next batches.
#[test]
fn a_sampled_column_that_fails_ends_the_sampling() {
    let (a, lu, p) = wrong_where_the_probe_is_blind(0);
    let mut demands = vec![50; 17];
    (demands[3], demands[16]) = (p, p);
    assert!(worst_of(&a, &lu, &demands) <= DEFAULT_TOLERANCE, "the batch that failed");
    demands[16] = 50;
    assert!(worst_of(&a, &lu, &demands) <= DEFAULT_TOLERANCE, "the next batch");
}

/// The same on a dense matrix, whose sample is one right-hand side in 256, also when they
/// come one at a time.
#[test]
fn one_solve_in_256_of_a_dense_matrix_is_checked() {
    let (a, lu, p) = wrong_where_the_probe_is_blind(200);
    assert!(lu.analysis.dense);
    for _ in 0..256 {
        assert!(worst_of(&a, &lu, &[250]) <= DEFAULT_TOLERANCE);
    }
    assert!(worst_of(&a, &lu, &[p]) <= DEFAULT_TOLERANCE, "the 257th solve");
    assert!(worst_of(&a, &lu, &[p]) <= DEFAULT_TOLERANCE, "the one after");
}

/// Refinement that makes the answer worse returns the best iterate, and its error.
#[test]
fn refinement_keeps_the_best_iterate() {
    let (a, lu, p) = wrong_where_the_probe_is_blind(0);
    let mut b = vec![0f64; a.n()];
    b[p] = 1.0;
    let mut x = b.clone();
    lu.solve(&mut x, false, CheckColumns::None).unwrap();
    let before = x.clone();
    let worse = |d: &mut [f64]| d.fill(1e3);
    let e = lu.refined(&worse, lu.matrix(), &b, &mut x, false, false);
    assert!(x == before && e < 1e-6, "{e:e}");
}

/// When no stage solves the system, the answer is an error and NaN: the last stage
/// does not accept what it reaches.
#[test]
fn an_answer_no_stage_can_refine_is_an_error() {
    let (a, mut lu, p) = wrong_where_the_probe_is_blind(0);
    // the check holds a matrix the factors, and both rescues, have nothing to do with
    let pivoted = Rescue::pivoted(a.view(), &Threads::one());
    assert!(lu.matched.set(None).is_ok() && lu.pivoted.set(pivoted).is_ok());
    lu.values.iter_mut().for_each(|v| *v *= 5.0);
    let mut x = vec![0f64; a.n()];
    x[p] = 1.0;
    let out = lu.solve(&mut x, false, CheckColumns::Sampled);
    assert!(matches!(out, Err(Error::AccuracyNotReached { column: 0, .. })), "{out:?}");
    assert!(x.iter().all(|v| v.is_nan()));
}

/// 4100 dense blocks of 16 (1,049,600 entries, so their analysis splits its work over
/// the threads), each with its largest entry of a column one row below the diagonal,
/// so that the matched rescue moves rows.
fn blocks() -> Csc {
    let (k, b) = (4100usize, 16usize);
    let mut t = Vec::with_capacity(k * b * b);
    for o in (0..k).map(|i| i * b) {
        for j in 0..b {
            for i in 0..b {
                let v = if i == (j + 1) % b {
                    10.0
                } else {
                    0.1 + 0.01 * ((i * 7 + j * 3 + o) % 11) as f64
                };
                t.push((o + i, o + j, v));
            }
        }
    }
    Csc::from_triplets(k * b, t)
}

/// `f` on a helper thread; fails when it does not end within `LIMIT`.
fn within_limit(what: &str, f: impl FnOnce() + Send + 'static) {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        f();
        tx.send(()).unwrap();
    });
    match rx.recv_timeout(LIMIT) {
        Ok(()) => {}
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("{what}: did not end in {LIMIT:?}"),
        Err(mpsc::RecvTimeoutError::Disconnected) => panic!("{what}: panicked"),
    }
}

/// One rescue made on first need, as `check_one` makes it, while every thread of the
/// factorization's pool waits on the same `OnceLock` (a batch whose columns all need
/// it): from a plain thread, and from a thread of that pool.
fn made_while_the_pool_waits(make: impl Fn() -> Option<Box<Rescue>> + Sync, threads: &Threads) {
    let pool = threads.pool().unwrap();
    // from a plain thread: the pool's 4 threads arrive while it makes it
    let cell = OnceLock::new();
    let started = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            cell.get_or_init(|| {
                started.store(true, SeqCst);
                std::thread::sleep(Duration::from_millis(100));
                make()
            })
        });
        while !started.load(SeqCst) {
            std::thread::yield_now();
        }
        pool.install(|| {
            rayon::scope(|r| {
                for _ in 0..4 {
                    r.spawn(|_| assert!(cell.get_or_init(&make).is_some()));
                }
            })
        });
    });
    // from a thread of the pool, the other three waiting on it
    let cell = OnceLock::new();
    pool.install(|| {
        rayon::scope(|r| {
            for _ in 0..4 {
                r.spawn(|_| {
                    let made = cell.get_or_init(|| {
                        std::thread::sleep(Duration::from_millis(100));
                        make()
                    });
                    assert!(made.is_some());
                });
            }
        })
    });
}

/// The init of a rescue must not need the threads that wait for it: it runs on a pool
/// of its own (`Threads::on_own_threads`). Were it to run on the factorization's pool, from a
/// plain thread its work would wait for threads that all wait on it.
#[test]
fn the_rescues_are_made_while_every_thread_of_the_pool_waits_on_them() {
    within_limit("the matched rescue", || {
        let a = blocks();
        let threads = Threads::new(4);
        let of = BtfSymbolic::new(a.view(), true, &Threads::one()).unwrap();
        made_while_the_pool_waits(
            || Rescue::matched(a.view(), &threads, Tuning::default(), &of),
            &threads,
        );
    });
    within_limit("the pivoted rescue", || {
        let a = blocks();
        let threads = Threads::new(4);
        made_while_the_pool_waits(|| Rescue::pivoted(a.view(), &threads), &threads);
    });
}
