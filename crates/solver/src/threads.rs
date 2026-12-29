//! The threads of a `Symbolic` and of everything made from it: `Options::threads`, and for
//! more than one, the pool that work is split on. The crate keeps no pool of its own and
//! never sends work to rayon's global pool: what runs in parallel runs on a `Threads`
//! that the caller's values hold, and with one thread it runs in sequence on the
//! calling thread.

use std::sync::{Arc, OnceLock};

/// A thread count and, for more than one, a pool of that many threads, made the first
/// time work is split on it. Clones share the pool; its threads end once the last clone
/// is dropped. (rayon's `ThreadPool::drop` only tells the threads to stop, it does not
/// wait for them: dropping the last clone from one of the pool's own threads cannot
/// deadlock. The crate's parallel jobs borrow what they work on, so none of them holds
/// a clone.)
#[derive(Clone)]
pub(crate) struct Threads {
    count: usize,
    pool: Option<Arc<OnceLock<rayon::ThreadPool>>>,
}

impl Threads {
    /// `count` threads, as `Options::resolve_thread_count` counts them. No pool is made
    /// here.
    pub(crate) fn new(count: usize) -> Threads {
        let count = crate::Options::resolve_thread_count(count);
        Threads { count, pool: (count > 1).then(Default::default) }
    }

    /// One thread: everything runs on the calling thread.
    pub(crate) fn one() -> Threads {
        Threads::new(1)
    }

    /// The thread count.
    pub(crate) fn count(&self) -> usize {
        self.count
    }

    /// The pool, made on the first call; None for one thread, where the caller runs the
    /// work in sequence.
    ///
    /// # Panics
    ///
    /// When the operating system refuses to start the threads.
    pub(crate) fn pool(&self) -> Option<Pool<'_>> {
        let count = self.count;
        self.pool.as_ref().map(|p| {
            Pool(p.get_or_init(|| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(count)
                    .thread_name(|i| format!("fastlca-{i}"))
                    .build()
                    .expect("the solver could not start its threads")
            }))
        })
    }

    /// Runs `f` on the calling thread, or, when that is a thread of another rayon pool and
    /// work may be split, on a plain thread that it waits for. For a call that gives its
    /// pool work many times (GMRES: once per product): its `install`s are then made from
    /// the plain thread, and none of them needs one of its own (see `Pool::install`,
    /// which is what keeps such a call from running the caller's jobs; this only saves
    /// the threads).
    pub(crate) fn call<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        let own = self
            .pool
            .as_ref()
            .and_then(|p| p.get())
            .is_some_and(|p| p.current_thread_index().is_some());
        if self.count > 1 && rayon::current_thread_index().is_some() && !own {
            on_plain_thread(f)
        } else {
            f()
        }
    }

    /// Runs `f` on threads of its own, as many as these (the same splits, so the same
    /// bits), which end when it returns; from a rayon thread, on a plain thread that the
    /// caller waits for. For the work inside the initialization of a `OnceLock` that
    /// jobs of these threads may wait on (the f64 factors made on first need, a rescue):
    ///
    /// * waiting for work it gave to a pool, a thread of that pool runs other jobs of
    ///   it, and one of those can be a job that wants the same `OnceLock`, on the thread
    ///   that is initializing it: it would wait on itself. The thread that initializes
    ///   here only waits, for the plain thread;
    /// * on these threads the work could find all of them waiting on the `OnceLock`, and
    ///   wait for them forever. Its own threads wait on nothing.
    ///
    /// What `f` builds must not keep the threads it was given: later work uses these.
    pub(crate) fn on_own_threads<R: Send>(&self, f: impl FnOnce(&Threads) -> R + Send) -> R {
        if self.count == 1 {
            // (nothing is split: no pool, no waiting)
            return f(self);
        }
        let own = Threads::new(self.count);
        if rayon::current_thread_index().is_some() { on_plain_thread(|| f(&own)) } else { f(&own) }
    }
}

/// `f` on a plain thread of its own, which the calling thread waits for (a panic in `f`
/// goes on in the caller).
fn on_plain_thread<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    std::thread::scope(|s| s.spawn(f).join()).unwrap_or_else(|p| std::panic::resume_unwind(p))
}

/// The pool of a `Threads`. The crate reaches rayon's pool only through this, so that
/// every `install` makes the choice below.
#[derive(Clone, Copy)]
pub(crate) struct Pool<'a>(&'a rayon::ThreadPool);

impl Pool<'_> {
    /// Runs `op` on the pool's threads, and returns its result. Called from one of them,
    /// `op` runs right there. Called from a plain thread, that thread waits.
    ///
    /// Called from a thread of another rayon pool (a program that calls the solver from
    /// its own parallel loop), rayon would have that thread run the jobs of its own pool
    /// while it waits: jobs of the caller, one of which can enter the solver again where
    /// this thread already is, inside the initialization of a `OnceLock` (the f64 factors
    /// made on first need, a rescue), and wait on itself forever. Such a caller waits on a
    /// plain thread instead, which runs `op` on the pool and runs nothing else: a call of
    /// the solver from another pool's thread is a plain blocking call. The plain thread
    /// costs one thread start per `install`.
    pub(crate) fn install<R: Send>(self, op: impl FnOnce() -> R + Send) -> R {
        if rayon::current_thread_index().is_some() && self.0.current_thread_index().is_none() {
            on_plain_thread(|| self.0.install(op))
        } else {
            self.0.install(op)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Threads;
    use crate::Options;

    /// Every pool of the crate is made from a `Threads`, so a count from a bad setting can't start
    /// millions of threads. (None starts here.)
    #[test]
    fn no_count_is_above_the_limit() {
        for count in [Options::MAX_THREADS + 1, 1 << 40, usize::MAX] {
            assert_eq!(Threads::new(count).count(), Options::MAX_THREADS);
        }
    }
}
