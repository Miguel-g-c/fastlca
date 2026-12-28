//! BLAS thread control (`blas_threads`). With Accelerate the control is compiled out, so these
//! tests only have teeth with another BLAS (Linux, Windows, OpenBLAS on macOS).
#![cfg(feature = "internals")]
// the guards have a `Drop` only where the BLAS has a thread control
#![allow(clippy::drop_non_drop)]

use fastlca_solver::internals::blas_threads;

// the guards change process-wide state with some BLAS libraries: one test at a time (a
// test that fails does not stop the others: they take the poisoned lock)
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// `blas_threads::control_interface()` after a factorization, so that this binary links the BLAS: GNU ld
/// with `--as-needed` (Ubuntu's default) drops a library that nothing in the binary
/// calls, and without it every test here sees "none" on Linux.
fn control_interface_with_the_blas_linked() -> &'static str {
    let m = fastlca_test_matrices::eco(200, 1, &fastlca_test_matrices::EcoParams::default());
    let opts = fastlca_solver::Options::new(fastlca_solver::Precision::F64);
    fastlca_solver::Symbolic::new(&m, &opts).unwrap().factor(&m).unwrap();
    blas_threads::control_interface()
}

#[test]
fn control_interface_is_one_of_the_known_kinds() {
    let kind = blas_threads::control_interface();
    assert!(["mkl", "openblas", "blis", "none"].contains(&kind), "unknown kind {kind}");
    if env!("FASTLCA_BLAS_KIND") == "accelerate" {
        assert_eq!(kind, "none");
        assert_eq!(blas_threads::current_threads(), None);
    }
    // a Windows build has the functions of the BLAS it links (an OpenMP build gives "none")
    if cfg!(windows) && kind != "none" {
        assert_eq!(env!("FASTLCA_BLAS_KIND"), kind);
    }
}

#[test]
fn guards_restore_the_thread_count() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let before = blas_threads::current_threads();
    {
        let g = blas_threads::hold_to_one_thread();
        assert!(!g.allows_threads());
        // nested, as a worker inside a worker (what the getter reports inside a guard
        // depends on the library)
        let g2 = blas_threads::hold_to_one_thread();
        drop(g2);
    }
    assert_eq!(
        blas_threads::current_threads(),
        before,
        "hold_to_one_thread() did not restore the count"
    );
    {
        let g = blas_threads::allow_threads(2);
        assert!(g.allows_threads());
    }
    assert_eq!(
        blas_threads::current_threads(),
        before,
        "allow_threads() did not restore the count"
    );
}

#[test]
fn guards_from_many_threads() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let before = blas_threads::current_threads();
    std::thread::scope(|s| {
        for t in 0..8 {
            s.spawn(move || {
                for i in 0..200 {
                    let _g = if (i + t) % 5 == 0 {
                        blas_threads::allow_threads(2)
                    } else {
                        blas_threads::hold_to_one_thread()
                    };
                    std::hint::black_box(blas_threads::current_threads());
                }
            });
        }
    });
    assert_eq!(blas_threads::current_threads(), before);
}

/// Two threads hold the BLAS at one thread, and their guards overlap: A takes one, then B,
/// then A drops its guard while B still holds. Where the setting is process-wide
/// (OpenBLAS, BLIS) the count stays at one until B drops, then goes back to what it was.
#[test]
fn overlapping_guards_of_two_threads() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let kind = control_interface_with_the_blas_linked();
    if kind == "none" {
        return;
    }
    let before = blas_threads::current_threads();
    if before == Some(1) {
        eprintln!("the BLAS starts at one thread: the count while B holds proves nothing here");
    }
    let step = std::sync::Barrier::new(2);
    let during = std::thread::scope(|s| {
        s.spawn(|| {
            let a = blas_threads::hold_to_one_thread();
            step.wait(); // A holds
            step.wait(); // B holds
            drop(a);
            step.wait(); // A dropped
        });
        let b = s.spawn(|| {
            step.wait();
            let b = blas_threads::hold_to_one_thread();
            step.wait();
            step.wait();
            let during = blas_threads::current_threads();
            drop(b);
            during
        });
        b.join().unwrap()
    });
    if kind == "openblas" || kind == "blis" {
        assert_eq!(during, Some(1), "the count went up while B still held the BLAS at one thread");
    }
    assert_eq!(
        blas_threads::current_threads(),
        before,
        "the count was not restored after both guards dropped"
    );
}

/// An `allow_threads` on one thread overlaps a `hold_to_one_thread` on another: the count is one while the
/// `hold_to_one_thread` holds, and comes back when both have dropped, in either order. This also
/// holds when the BLAS starts at one thread (`OPENBLAS_NUM_THREADS=1`).
#[test]
fn allow_threads_overlapping_hold_to_one_thread() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let kind = control_interface_with_the_blas_linked();
    if kind == "none" {
        return;
    }
    let before = blas_threads::current_threads();
    for allow_drops_first in [true, false] {
        let step = std::sync::Barrier::new(2);
        let during = std::thread::scope(|s| {
            s.spawn(|| {
                let a = blas_threads::allow_threads(4);
                step.wait(); // A allows threads
                step.wait(); // B holds
                if allow_drops_first {
                    drop(a);
                    step.wait();
                } else {
                    step.wait(); // B dropped
                    drop(a);
                }
            });
            let b = s.spawn(|| {
                step.wait();
                let b = blas_threads::hold_to_one_thread();
                let during = blas_threads::current_threads();
                step.wait();
                if allow_drops_first {
                    step.wait(); // A dropped
                    drop(b);
                } else {
                    drop(b);
                    step.wait();
                }
                during
            });
            b.join().unwrap()
        });
        if kind == "openblas" || kind == "blis" {
            assert_eq!(
                during,
                Some(1),
                "an allow_threads of another thread lifted the count while B held it at one"
            );
        }
        assert_eq!(
            blas_threads::current_threads(),
            before,
            "the count was not restored (the allow_threads guard dropped first: {allow_drops_first})"
        );
    }
}

/// An OpenMP build of OpenBLAS (Homebrew's) is left alone: the solver finds no control
/// for it (and it finds the control of a pthreads build). From 0.3.34 a count set with `openblas_set_num_threads` stays for the life of
/// the process, and a product split more ways than the OpenMP team of the calling thread
/// never returns: in the solver, or later in the program that called it.
#[cfg(unix)]
#[test]
#[allow(unsafe_code)]
fn an_openmp_openblas_is_left_alone() {
    use std::ffi::{c_char, c_int, c_void};
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    unsafe extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    let kind = control_interface_with_the_blas_linked();
    // RTLD_DEFAULT of dlfcn.h: -2 on macOS, null on glibc and musl
    let global: *mut c_void = if cfg!(target_os = "macos") {
        std::ptr::without_provenance_mut(-2isize as usize)
    } else {
        std::ptr::null_mut()
    };
    // SAFETY: dlsym reads the name up to its NUL and returns an address or null.
    // `openblas_get_parallel(void) -> int` returns how the library was built: 0 sequential,
    // 1 pthreads, 2 OpenMP.
    let built = unsafe {
        let p = dlsym(global, c"openblas_get_parallel".as_ptr());
        if p.is_null() {
            return;
        }
        std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> c_int>(p)()
    };
    if built == 2 {
        assert_eq!(kind, "none", "the solver controls an OpenMP build of OpenBLAS");
    }
    // and a pthreads build is found: with "none" here the tests of the guards, and
    // those of pools.rs, would return early and say nothing
    if built == 1 && env!("FASTLCA_BLAS_KIND") == "openblas" {
        assert_eq!(kind, "openblas", "the solver did not find the control of a pthreads OpenBLAS");
    }
}

/// A big dense front factored with 4 threads, under an OpenMP limit below 4
/// (`OMP_NUM_THREADS=1` with Homebrew's OpenBLAS, `FASTLCA_BLAS=openblas`). An OpenMP build
/// of OpenBLAS 0.3.34 set to 4 threads splits the product 4 ways on a team of one, and
/// the call never returns: the factorization ends only because the solver leaves the
/// count of such a build alone.
#[test]
fn a_front_with_4_threads_finishes_under_an_openmp_limit() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let a = fastlca_test_matrices::dense(1000, 0.9, 61);
    let opts = fastlca_solver::Options::new(fastlca_solver::Precision::F64).threads(4);
    let lu = fastlca_solver::Symbolic::new(&a, &opts).unwrap().factor(&a).unwrap();
    assert!(lu.info().contains("dense_front"), "{}", lu.info());
}

/// The cap of the vector level only lowers what the CPU has, and lifting it gives the
/// level of the CPU back. (aarch64 has one level: the names are all "baseline" there.)
#[test]
fn the_simd_cap_lowers_the_level_and_lifts_again() {
    use fastlca_solver::internals::simd::{Level, cap, level_name};
    let best = level_name();
    cap(Level::Baseline);
    assert_eq!(level_name(), "baseline");
    cap(Level::Avx2);
    assert_eq!(level_name(), if best == "baseline" { "baseline" } else { "avx2" });
    cap(Level::Avx512);
    assert_eq!(level_name(), best, "the widest cap is the level of this CPU");
}
