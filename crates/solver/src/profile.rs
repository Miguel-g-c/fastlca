//! Where the time goes: counters per stage and one line per lap of the analysis, behind
//! the cargo feature `profile`.
//!
//! Without the feature nothing here costs anything: the timer has no field and reads no
//! clock, no counter exists and no line is formatted. With it, the counters and the
//! lines are one set for the whole process, and [`report`] returns them and starts
//! again. Timing runs are made without the feature, since a clock read per supernode is
//! itself time.
//!
//! The feature is a development tool, not a stable interface. What `report` returns is
//! text for a person and changes with the code it measures.

/// What a counter adds up.
#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "profile"), allow(dead_code))]
pub(crate) enum Stage {
    /// Factorization: assembly of the fronts (allocation, entries, updates of children).
    Assemble,
    /// Factorization: elimination of the fronts.
    Eliminate,
    /// Blocked LU of a big front: the base cases (LAPACK getrf).
    LuBase,
    /// Blocked LU of a big front: row swaps.
    LuSwaps,
    /// Blocked LU of a big front: triangular solves.
    LuTrsm,
    /// Blocked LU of a big front: products.
    LuGemm,
    /// One to four right-hand sides: supernodes with 256 pivots or more.
    SolveBigFronts,
    /// One to four right-hand sides: the other supernodes.
    SolveSmallFronts,
    /// A batch solve, in all.
    SolveBatch,
    /// A batch solve: the blocks of 1000 rows or more.
    SolveBigBlocks,
}

#[cfg(feature = "profile")]
mod imp {
    use super::Stage;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    impl Stage {
        /// Every stage, in the order of the report.
        const ALL: [Stage; 10] = [
            Stage::Assemble,
            Stage::Eliminate,
            Stage::LuBase,
            Stage::LuSwaps,
            Stage::LuTrsm,
            Stage::LuGemm,
            Stage::SolveBigFronts,
            Stage::SolveSmallFronts,
            Stage::SolveBatch,
            Stage::SolveBigBlocks,
        ];

        /// The stage as the report names it.
        const fn name(self) -> &'static str {
            match self {
                Stage::Assemble => "factor: assemble",
                Stage::Eliminate => "factor: eliminate",
                Stage::LuBase => "big front LU: base getrf",
                Stage::LuSwaps => "big front LU: swaps",
                Stage::LuTrsm => "big front LU: trsm",
                Stage::LuGemm => "big front LU: gemm",
                Stage::SolveBigFronts => "solve (1 to 4 columns): fronts of 256 pivots or more",
                Stage::SolveSmallFronts => "solve (1 to 4 columns): other fronts",
                Stage::SolveBatch => "solve (batch): total",
                Stage::SolveBigBlocks => "solve (batch): blocks of 1000 rows or more",
            }
        }
    }

    /// Nanoseconds per stage, summed over the threads that worked on it.
    static NS: [AtomicU64; Stage::ALL.len()] = [const { AtomicU64::new(0) }; Stage::ALL.len()];

    /// Lines kept at most between two reports.
    const KEEP: usize = 4096;

    /// The lines of `note` since the last report, and how many more were dropped.
    static LINES: Mutex<(Vec<String>, usize)> = Mutex::new((Vec::new(), 0));

    /// A clock started at `start`.
    pub(crate) struct Timer(Instant);

    impl Timer {
        pub(crate) fn start() -> Timer {
            Timer(Instant::now())
        }

        /// Milliseconds since the start.
        pub(crate) fn ms(&self) -> f64 {
            self.0.elapsed().as_secs_f64() * 1e3
        }

        /// Adds the time since the start to the counter of `stage`.
        pub(crate) fn add(&self, stage: Stage) {
            NS[stage as usize].fetch_add(self.0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    /// Keeps one line for the next report. The line is made before the lock is taken,
    /// so threads that note at the same time wait for a push, not for a format.
    pub(crate) fn note(line: impl FnOnce() -> String) {
        let line = line();
        let mut kept = LINES.lock().unwrap();
        if kept.0.len() < KEEP {
            kept.0.push(line);
        } else {
            kept.1 += 1;
        }
    }

    /// The lines noted and the seconds per stage since the last report (or the start of
    /// the process), as text. The counters and the lines start again.
    pub fn report() -> String {
        let (lines, dropped) = std::mem::take(&mut *LINES.lock().unwrap());
        let mut out = String::new();
        for line in lines {
            out.push_str(&line);
            out.push('\n');
        }
        if dropped > 0 {
            out.push_str(&format!("({dropped} more lines not kept)\n"));
        }
        for stage in Stage::ALL {
            let ns = NS[stage as usize].swap(0, Ordering::Relaxed);
            if ns > 0 {
                out.push_str(&format!("{}: {:.4} s\n", stage.name(), ns as f64 * 1e-9));
            }
        }
        out
    }
}

#[cfg(not(feature = "profile"))]
mod imp {
    use super::Stage;

    /// No clock without the feature `profile`.
    pub(crate) struct Timer;

    impl Timer {
        #[inline(always)]
        pub(crate) fn start() -> Timer {
            Timer
        }

        #[inline(always)]
        pub(crate) fn ms(&self) -> f64 {
            0.0
        }

        #[inline(always)]
        pub(crate) fn add(&self, _stage: Stage) {}
    }

    #[inline(always)]
    pub(crate) fn note(_line: impl FnOnce() -> String) {}
}

#[cfg(feature = "profile")]
pub use imp::report;
pub(crate) use imp::{Timer, note};

/// Runs `f` and adds its time to the counter of `stage`.
#[inline(always)]
pub(crate) fn time<R>(stage: Stage, f: impl FnOnce() -> R) -> R {
    let t = Timer::start();
    let r = f();
    t.add(stage);
    r
}
