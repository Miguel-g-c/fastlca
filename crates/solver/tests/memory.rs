//! What a factorization holds once it is made, and the peak of a refactorization, counted
//! by an allocator that wraps the system's for the whole process. This file holds one
//! test: the counts are those of the process, and another test running beside it would
//! add its own.

use fastlca_solver::{Options, Precision, Symbolic};
use fastlca_test_matrices as test_matrices;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// The system allocator, with the bytes the process holds and the most it has held.
struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grew(bytes: usize) {
    let now = LIVE.fetch_add(bytes, Relaxed) + bytes;
    PEAK.fetch_max(now, Relaxed);
}

// The one `unsafe` the rules allow outside the libraries' calls into C: a counting
// allocator in a test file.
#[allow(unsafe_code, clippy::undocumented_unsafe_blocks)]
// SAFETY: every method passes its arguments to the system allocator unchanged and returns
// what it returns. The counters are atomics and allocate nothing.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            grew(layout.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            grew(layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size >= layout.size() {
                grew(new_size - layout.size());
            } else {
                LIVE.fetch_sub(layout.size() - new_size, Relaxed);
            }
        }
        p
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn live() -> usize {
    LIVE.load(Relaxed)
}

/// A factorization holds its factors at their size: the L panel of a front is its k
/// pivot columns, not the r × r front it was eliminated in. So does a refactorization,
/// whose peak holds the old factors and the new ones. On a fixed synthetic technology
/// matrix, 1 thread. It counts the bytes Rust asks the allocator for,
/// not what the allocator keeps (mimalloc keeps a panel that stays above half of its
/// front).
///
/// On eco(4000, 7) a factorization holds 6.54 MB in f64 and 3.70 MB in mixed precision
/// (f32 factors); with the L panels at the capacity of their fronts it would hold 21.53
/// and 11.19 MB. A refactorization peaks 17.18 MB in f64 and 8.62 MB in mixed above what
/// the factorization held, the old factors alive while the new ones are made; with the
/// fronts held it would peak 32.16 and 16.11 MB above. The bound of the peak is the first
/// number with about 16% to spare, so the test fails if a refactorization holds its
/// fronts again.
#[test]
fn a_factorization_holds_its_factors_at_their_size() {
    let a = test_matrices::eco(4000, 7, &test_matrices::EcoParams::default());
    for (prec, bound, peak_bound) in
        [(Precision::F64, 8_000_000, 20_000_000), (Precision::Mixed, 4_500_000, 10_000_000)]
    {
        let sym = Symbolic::new(&a, &Options::new(prec).threads(1)).unwrap();
        // a first factorization makes what the analysis keeps for the next ones
        drop(sym.factor(&a).unwrap());
        let before = live();
        let mut lu = sym.factor(&a).unwrap();
        let held = live().saturating_sub(before);
        println!("{prec:?}: a factorization holds {held} bytes");
        assert!(held <= bound, "{prec:?}: a factorization holds {held} bytes, more than {bound}");
        let start = live();
        PEAK.store(start, Relaxed);
        lu.refactor(&a).unwrap();
        let above = PEAK.load(Relaxed).saturating_sub(start);
        println!(
            "{prec:?}: a refactorization peaks {above} bytes above what the factorization held"
        );
        assert!(
            above <= peak_bound,
            "{prec:?}: a refactorization peaks {above} bytes above what the factorization held, more than {peak_bound}"
        );
        drop(lu);
    }
}
