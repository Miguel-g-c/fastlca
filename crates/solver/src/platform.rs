//! Memory behavior of the host platform (Linux/glibc, Windows), where it decides the speed of
//! the factorization.
//!
//! A multifrontal factorization allocates one dense front per supernode and frees it a
//! moment later. glibc serves a block above its `mmap` threshold (128 KiB at first) with
//! its own `mmap` and returns it to the kernel on `free`, so the next front pays for fresh
//! page faults, and from several threads for the kernel's address-space lock. glibc raises
//! the threshold to the size of each such block freed, up to 32 MiB, and that is not
//! enough for the factorization: a new factorization still pays, on every call, page
//! faults that the setting below removes. macOS keeps freed blocks mapped and does not
//! have the problem.
//!
//! * [`tune_allocator`] tells glibc to keep such blocks in its heap. On Linux with glibc,
//!   a program that makes new factorizations should call it once, when it starts or is
//!   loaded, unless its peak memory matters more (see below). It matters most with
//!   several threads. The library never calls it: the setting is for the whole process
//!   and permanent.
//! * The factorization asks for transparent huge pages under each big front (the dense
//!   root front of a technology matrix is tens of megabytes: 2 MB pages cut its page
//!   faults by 500 and the TLB misses of its scattered assembly), unless
//!   `Tuning::huge_pages` (feature `internals`) is off.
//!
//! Off Linux/glibc, [`tune_allocator`] does nothing and no huge pages are asked for.
//!
//! What [`tune_allocator`] buys and costs:
//!
//! * A new factorization gains the most, and more with several threads: without the
//!   setting it can take several times as long.
//! * A refactorization gains less.
//! * Solves gain little or nothing: their allocations cause next to no page faults
//!   either way.
//! * Its price is memory: the peak of the process is higher, since freed blocks stay in the
//!   heap.
//! * With it on, a big factorization still faults its memory in on every call: its blocks
//!   above 32 MiB, which no setting keeps.
//! * What a page fault costs differs widely between machines, so the gain is to be
//!   measured where the program runs: a container on a laptop shows whether a call
//!   faults, not what that costs on a server.
//!
//! A factorization holds its L panels at their size: the front is cut to its pivot
//! columns with `Vec::shrink_to_fit`. glibc splits a heap block in place and shrinks a
//! mapped one with `mremap`; mimalloc (see Windows below) keeps a block that stays above
//! half of its size and copies a smaller one; macOS shrinks in place and copies when the
//! new size falls in a smaller size class. A refactorization makes its new factors while
//! the old ones are alive: freeing them first would lower its peak, but without this
//! setting glibc gives their memory back and the new factors fault it in again, which
//! makes the refactorization slower.
//!
//! The thread count of the BLAS is one more setting of the process that the solver
//! changes while it works: [`disable_blas_thread_control`] is for a program that sets it
//! itself.
//!
//! Windows has the same problem with no switch to turn it off: the process heap serves
//! every block above about 1 MB with its own `VirtualAlloc` and releases it on free. The
//! remedy there is an allocator that keeps freed memory, such as mimalloc. A global allocator
//! is the choice of a program, so this crate never installs one.

// `unsafe` here: calls into the C library and the operating system (allocator, huge pages)
#![allow(unsafe_code)]

#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod imp {
    use std::os::raw::{c_int, c_void};

    unsafe extern "C" {
        fn mallopt(param: c_int, value: c_int) -> c_int;
        fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }
    const M_TRIM_THRESHOLD: c_int = -1;
    const M_TOP_PAD: c_int = -2;
    const M_MMAP_THRESHOLD: c_int = -3;
    const MADV_HUGEPAGE: c_int = 14;

    pub fn tune_allocator() -> bool {
        // SAFETY: mallopt is glibc's `int mallopt(int param, int value)`, declared above
        // with that signature. It takes two integers, touches no memory of ours, and
        // returns 0 for a parameter or value it does not accept.
        unsafe {
            // blocks up to 32 MB (the largest glibc allows) from the heap, not from mmap
            let a = mallopt(M_MMAP_THRESHOLD, 1 << 25);
            // the heap is not shrunk between factorizations, and grows 64 MB at a time
            let b = mallopt(M_TRIM_THRESHOLD, c_int::MAX);
            let c = mallopt(M_TOP_PAD, 1 << 26);
            a == 1 && b == 1 && c == 1
        }
    }

    pub fn advise_huge(ptr: *mut u8, bytes: usize) {
        const HUGE: usize = 2 << 20;
        if bytes < 2 * HUGE {
            return;
        }
        // the 2 MB-aligned interior of the buffer
        let start = (ptr as usize).next_multiple_of(HUGE);
        let end = (ptr as usize + bytes) & !(HUGE - 1);
        if end > start {
            // SAFETY: [start, end) is page-aligned and inside the buffer of `bytes` bytes at
            // `ptr`, which the caller holds (`advise_huge` takes it as `&mut [T]`).
            // MADV_HUGEPAGE is advice: it changes neither the contents nor the mapping, and
            // a kernel without transparent huge pages returns an error, which is ignored.
            unsafe { madvise(start as *mut c_void, end - start, MADV_HUGEPAGE) };
        }
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
mod imp {
    pub fn tune_allocator() -> bool {
        false
    }
    pub fn advise_huge(_ptr: *mut u8, _bytes: usize) {}
}

/// Keeps freed blocks in the process heap (glibc `mallopt`), once. Returns whether the
/// settings were applied. A second call does nothing and returns what the first did; a
/// call from another thread at the same time waits for the first and does the same. See
/// the module documentation.
///
/// Not run here, since it changes the allocator of the whole process:
///
/// ```no_run
/// // once, when the program starts, before its first factorization
/// let applied = fastlca_solver::platform::tune_allocator();
/// // false where there is nothing to set (macOS, Windows, musl)
/// # let _ = applied;
/// ```
pub fn tune_allocator() -> bool {
    static DONE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DONE.get_or_init(imp::tune_allocator)
}

/// Tells the solver to leave the thread count of the BLAS alone. Without this call it
/// holds OpenBLAS, MKL and BLIS to one thread inside its own parallel regions and on
/// small fronts, and gives them the threads of the factorization on the big fronts,
/// whatever their own environment variables say. (Accelerate decides for itself: with it
/// there is nothing to leave alone. An OpenMP build of OpenBLAS is left alone in any
/// case: it follows `OMP_NUM_THREADS`.)
///
/// The choice is one per process, and it is made when the solver first looks for the
/// control functions of the BLAS: call this before the first factorization. Returns
/// whether the solver leaves the BLAS alone from now on, which is false when a
/// factorization got there first and found the functions.
pub fn disable_blas_thread_control() -> bool {
    crate::blas_threads::leave_alone()
}

/// Asks for transparent huge pages under a buffer that has just been allocated and
/// not yet written (4 MB or more; smaller buffers are left alone). The factorization
/// calls it for its fronts unless `Tuning::huge_pages` is off.
pub(crate) fn advise_huge<T>(buf: &mut [T]) {
    imp::advise_huge(buf.as_mut_ptr() as *mut u8, std::mem::size_of_val(buf));
}
