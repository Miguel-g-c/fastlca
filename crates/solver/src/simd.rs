//! Run-time selection of the vector instruction set for the hand-written kernels.
//!
//! The crate is compiled for the baseline of its target (SSE2 on x86-64, NEON on
//! aarch64), so one binary runs everywhere. On aarch64 the baseline is all there is. On
//! x86-64 the kernels are four to eight times narrower than the machine: `run` executes
//! a closure inside a function compiled with AVX2 or AVX-512 enabled, chosen once from
//! what the CPU reports. The closure and everything it calls must be `#[inline(always)]`
//! so that their loops are compiled (auto-vectorized) with those features.
//!
//! The choice is one setting of the process. A benchmark lowers it with `cap` (feature
//! `internals`); the crate reads no variable for it.

// `unsafe` here: entering a function compiled for AVX2 or AVX-512, after the CPU was asked
#![allow(unsafe_code)]

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::sync::atomic::{AtomicU8, Ordering};

    static LEVEL: AtomicU8 = AtomicU8::new(u8::MAX);

    /// The widest level this CPU has: 2 with AVX-512 (F, VL, DQ, BW) and AVX2 with FMA,
    /// 1 with AVX2 and FMA, else 0.
    fn best() -> u8 {
        let has_avx512 = std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx512bw");
        let has_avx2_fma =
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        if has_avx512 && has_avx2_fma {
            2
        } else if has_avx2_fma {
            1
        } else {
            0
        }
    }

    #[cold]
    fn detect() -> u8 {
        let level = best();
        // (a cap set by another thread in the meantime stands)
        match LEVEL.compare_exchange(u8::MAX, level, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => level,
            Err(set) => set,
        }
    }

    /// The level from now on: what this CPU has, or `max` when that is lower.
    #[cfg(feature = "internals")]
    pub fn cap(max: u8) {
        LEVEL.store(best().min(max), Ordering::Relaxed);
    }

    #[inline(always)]
    pub fn level() -> u8 {
        let level = LEVEL.load(Ordering::Relaxed);
        if level == u8::MAX { detect() } else { level }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn avx2<R>(f: impl FnOnce() -> R) -> R {
        f()
    }

    #[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw,avx2,fma")]
    pub unsafe fn avx512<R>(f: impl FnOnce() -> R) -> R {
        f()
    }
}

/// Runs `f` compiled for the widest vector instructions of this CPU.
#[inline(always)]
pub fn run<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    {
        match x86::level() {
            // SAFETY: level 2 means that this CPU reported avx512f, avx512vl, avx512dq,
            // avx512bw, avx2 and fma (`best`; `cap` can only lower the level), the
            // features `avx512` is compiled with
            2 => unsafe { x86::avx512(f) },
            // SAFETY: level 1 or more means that this CPU reported avx2 and fma, the
            // features `avx2` is compiled with
            1 => unsafe { x86::avx2(f) },
            _ => f(),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        f()
    }
}

/// The vector instructions `run` may select, from the narrowest.
#[cfg(feature = "internals")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// What the crate is compiled for: SSE2 on x86-64, NEON on aarch64.
    Baseline = 0,
    /// AVX2 and FMA.
    Avx2 = 1,
    /// AVX-512 (F, VL, DQ, BW) with AVX2 and FMA.
    Avx512 = 2,
}

/// Caps what `run` selects from now on, in the whole process: the level of this CPU, or
/// `max` when that is lower. For benchmarks, which call it before the first
/// factorization. `Level::Avx512` lifts the cap. Nothing to cap off x86-64.
#[cfg(feature = "internals")]
pub fn cap(max: Level) {
    #[cfg(target_arch = "x86_64")]
    x86::cap(max as u8);
    #[cfg(not(target_arch = "x86_64"))]
    let _ = max;
}

/// "avx512" | "avx2" | "baseline": what `run` selects on this machine.
#[cfg(feature = "internals")]
pub fn level_name() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        match x86::level() {
            2 => "avx512",
            1 => "avx2",
            _ => "baseline",
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        "baseline"
    }
}
