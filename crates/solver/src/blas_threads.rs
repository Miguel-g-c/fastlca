//! Thread count of the BLAS the process is linked with, read and set at run time.
//!
//! Accelerate decides on its own and does well beside our thread pools. A pthreads build
//! of OpenBLAS, MKL and BLIS do not: a BLAS call made from each of T worker threads starts T BLAS threads of its
//! own, and a GEMM on a front of a few hundred rows wakes a thread pool for work that
//! takes microseconds. Where our code is the parallel one (subtrees of the elimination
//! tree, blocks of right-hand sides) the BLAS is held to one thread, and it gets its
//! threads back for the big fronts at the top of the tree.
//!
//! The control functions are looked up by name (`dlsym`), so the crate links against any
//! CBLAS: without them (reference BLAS) every call here is a no-op. Windows has no such lookup
//! in the libraries a module links, only in one library or in all that are loaded, and another
//! copy of the BLAS in the process can export the same names (NumPy's OpenBLAS does). There
//! the build knows which BLAS it links, and the functions are linked like the rest of it. With
//! Accelerate the module is compiled as empty inline functions, so the solver's hot paths carry
//! none of it. Another BLAS on macOS (Homebrew's OpenBLAS) is
//! looked up as on Linux. An OpenMP build of OpenBLAS is left alone: it takes its count
//! from OpenMP at each call, and setting it can hang later calls (see BLAS.md).
//!
//! A program that sets the thread count of its BLAS itself turns all of this off with
//! `platform::disable_blas_thread_control`, before the first factorization.

// `unsafe` here: looking up and calling the thread-control functions of the linked BLAS
#![allow(unsafe_code)]

#[cfg(fastlca_blas_kind = "accelerate")]
mod imp {
    /// Nothing to restore. Not `Send`, as with the other libraries.
    pub struct BlasThreadsGuard(bool, std::marker::PhantomData<*const ()>);

    impl BlasThreadsGuard {
        /// True for a guard made by `allow_threads`.
        #[inline(always)]
        pub fn allows_threads(&self) -> bool {
            self.0
        }
    }

    /// "none": no control interface.
    #[cfg(feature = "internals")]
    pub fn control_interface() -> &'static str {
        "none"
    }

    /// None: the thread count of Accelerate is unknown.
    #[cfg(feature = "internals")]
    #[inline(always)]
    pub fn current_threads() -> Option<usize> {
        None
    }

    /// Nothing is controlled here.
    pub fn leave_alone() -> bool {
        true
    }

    /// A guard that does nothing.
    #[inline(always)]
    pub fn hold_to_one_thread() -> BlasThreadsGuard {
        BlasThreadsGuard(false, std::marker::PhantomData)
    }

    /// A guard that does nothing.
    #[inline(always)]
    pub fn allow_threads(_n: usize) -> BlasThreadsGuard {
        BlasThreadsGuard(true, std::marker::PhantomData)
    }
}

#[cfg(not(fastlca_blas_kind = "accelerate"))]
mod imp {
    use std::marker::PhantomData;
    use std::os::raw::c_int;
    #[cfg(not(windows))]
    use std::os::raw::{c_char, c_void};
    use std::sync::OnceLock;

    #[cfg(not(windows))]
    unsafe extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    /// The global scope of the process, as dlfcn.h defines it: null on glibc and musl,
    /// -2 on macOS.
    #[cfg(not(any(windows, target_os = "macos")))]
    const RTLD_DEFAULT: *mut c_void = std::ptr::null_mut();
    #[cfg(target_os = "macos")]
    const RTLD_DEFAULT: *mut c_void = std::ptr::without_provenance_mut(-2isize as usize);

    type SetLocalFn = unsafe extern "C" fn(c_int) -> c_int;
    type SetIntFn = unsafe extern "C" fn(c_int);
    type SetWideFn = unsafe extern "C" fn(i64);
    type GetIntFn = unsafe extern "C" fn() -> c_int;
    type GetWideFn = unsafe extern "C" fn() -> i64;

    /// A process-wide setter: `int` (OpenBLAS) or BLIS's 64-bit `dim_t`.
    #[cfg_attr(windows, allow(dead_code))] // a Windows build has the functions of one BLAS
    #[derive(Clone, Copy)]
    enum SetFn {
        Int(SetIntFn),
        Wide(SetWideFn),
    }

    impl SetFn {
        /// # Safety
        ///
        /// `self` holds the address of a function of the signature of its variant.
        unsafe fn call(self, n: c_int) {
            // SAFETY: the caller's contract; the function takes an integer by value and
            // touches no memory of ours
            unsafe {
                match self {
                    SetFn::Int(f) => f(n),
                    SetFn::Wide(f) => f(n as i64),
                }
            }
        }
    }

    #[cfg_attr(windows, allow(dead_code))] // a Windows build has the functions of one BLAS
    #[derive(Clone, Copy)]
    enum GetFn {
        Int(GetIntFn),
        Wide(GetWideFn),
    }

    impl GetFn {
        /// # Safety
        ///
        /// `self` holds the address of a function of the signature of its variant.
        unsafe fn call(self) -> c_int {
            // SAFETY: the caller's contract; the function takes nothing and returns an integer
            unsafe {
                match self {
                    GetFn::Int(f) => f(),
                    // BLIS answers -1 while its count was never set, and then runs on one
                    // thread: 1 is both what it does and what to restore after an `allow_threads`
                    GetFn::Wide(f) => f().clamp(1, 1 << 20) as c_int,
                }
            }
        }
    }

    struct BlasControl {
        /// sets the count for the calling thread only and returns the previous setting
        /// (MKL_Set_Num_Threads_Local)
        set_local: Option<SetLocalFn>,
        /// process-wide (openblas_set_num_threads, bli_thread_set_num_threads)
        set_global: Option<SetFn>,
        get: Option<GetFn>,
        // read by `control_interface`, which only the `internals` feature exports
        #[cfg_attr(not(feature = "internals"), allow(dead_code))]
        name: &'static str,
    }

    /// The addresses of `names` (null where missing), all from one library.
    #[cfg(not(windows))]
    fn lookup<const N: usize>(names: [&[u8]; N]) -> [*mut c_void; N] {
        names.map(|name| {
            debug_assert!(name.ends_with(b"\0"));
            // SAFETY: dlsym reads `name` up to its NUL and returns an address or null. That
            // is within `name` only if it ends in \0: every caller (`blas_control`) passes literals
            // that do, which debug builds check. RTLD_DEFAULT is the value of dlfcn.h.
            unsafe { dlsym(RTLD_DEFAULT, name.as_ptr() as *const c_char) }
        })
    }

    /// No control: of a BLAS that has none, or because the program asked (`leave_alone`).
    const NONE: BlasControl =
        BlasControl { set_local: None, set_global: None, get: None, name: "none" };

    /// What `openblas_get_parallel` answers: 0 sequential, 1 pthreads, 2 OpenMP. An OpenMP build is
    /// left alone: it takes its count from OpenMP at each call, and from 0.3.34 a count set here
    /// stays for the life of the process, where a product split more ways than the OpenMP team
    /// of the calling thread never returns.
    #[cfg_attr(windows, allow(dead_code))] // a Windows build has the functions of one BLAS
    const OPENMP: c_int = 2;

    /// The control interface of the BLAS, looked up once per process.
    static BLAS_CONTROL: OnceLock<BlasControl> = OnceLock::new();

    fn blas_control() -> &'static BlasControl {
        BLAS_CONTROL.get_or_init(find_blas_control)
    }

    /// From now on the thread count of the BLAS is neither read nor set. It only takes
    /// if nothing has looked the control up yet: a guard that is alive restores through
    /// the interface it was made with. Returns whether the BLAS is left alone.
    pub fn leave_alone() -> bool {
        let c = BLAS_CONTROL.get_or_init(|| NONE);
        c.set_local.is_none() && c.set_global.is_none()
    }

    /// The functions of the BLAS this build links, linked like the rest of it.
    #[cfg(windows)]
    fn find_blas_control() -> BlasControl {
        #[cfg(fastlca_blas_kind = "openblas")]
        {
            unsafe extern "C" {
                fn openblas_set_num_threads(n: c_int);
                fn openblas_get_num_threads() -> c_int;
                fn openblas_get_parallel() -> c_int;
            }
            // SAFETY: takes nothing and returns an integer
            if unsafe { openblas_get_parallel() } == OPENMP {
                return NONE;
            }
            BlasControl {
                set_local: None,
                set_global: Some(SetFn::Int(openblas_set_num_threads)),
                get: Some(GetFn::Int(openblas_get_num_threads)),
                name: "openblas",
            }
        }
        #[cfg(fastlca_blas_kind = "mkl")]
        {
            unsafe extern "C" {
                fn MKL_Set_Num_Threads_Local(n: c_int) -> c_int;
                fn MKL_Get_Max_Threads() -> c_int;
            }
            BlasControl {
                set_local: Some(MKL_Set_Num_Threads_Local),
                set_global: None,
                get: Some(GetFn::Int(MKL_Get_Max_Threads)),
                name: "mkl",
            }
        }
        #[cfg(fastlca_blas_kind = "blis")]
        {
            unsafe extern "C" {
                fn bli_thread_set_num_threads(n: i64);
                fn bli_thread_get_num_threads() -> i64;
            }
            BlasControl {
                set_local: None,
                set_global: Some(SetFn::Wide(bli_thread_set_num_threads)),
                get: Some(GetFn::Wide(bli_thread_get_num_threads)),
                name: "blis",
            }
        }
        #[cfg(not(any(
            fastlca_blas_kind = "openblas",
            fastlca_blas_kind = "mkl",
            fastlca_blas_kind = "blis"
        )))]
        NONE
    }

    /// The functions found by name. `dlsym` follows the link order, and every BLAS is tried.
    #[cfg(not(windows))]
    fn find_blas_control() -> BlasControl {
        use std::mem::transmute;
        let some = |p: *mut c_void| if p.is_null() { None } else { Some(p) };
        // SAFETY: each non-null address comes from a lookup of the function of that name
        // in the library that exports it, and is converted to that function's C
        // signature: MKL_Set_Num_Threads_Local(int) -> int, MKL_Get_Max_Threads() -> int,
        // bli_thread_set_num_threads(dim_t), bli_thread_get_num_threads() -> dim_t, with
        // dim_t a 64-bit integer (BLIS's default; a BLIS configured with 32-bit integers
        // would not match), openblas_set_num_threads(int), openblas_get_num_threads() -> int,
        // openblas_get_parallel() -> int. The last is also called here.
        unsafe {
            let [set, get] = lookup([b"MKL_Set_Num_Threads_Local\0", b"MKL_Get_Max_Threads\0"]);
            if let Some(set) = some(set) {
                return BlasControl {
                    set_local: Some(transmute::<*mut c_void, SetLocalFn>(set)),
                    set_global: None,
                    get: some(get).map(|p| GetFn::Int(transmute::<*mut c_void, GetIntFn>(p))),
                    name: "mkl",
                };
            }
            // BLIS (AOCL): 64-bit arguments, taken as one setting per process (BLAS.md: up to 0.9)
            let [set, get] =
                lookup([b"bli_thread_set_num_threads\0", b"bli_thread_get_num_threads\0"]);
            if let Some(set) = some(set) {
                return BlasControl {
                    set_local: None,
                    set_global: Some(SetFn::Wide(transmute::<*mut c_void, SetWideFn>(set))),
                    get: some(get).map(|p| GetFn::Wide(transmute::<*mut c_void, GetWideFn>(p))),
                    name: "blis",
                };
            }
            // OpenBLAS, pthreads build: one setting for the process (its `_local` setter
            // from 0.3.27 too)
            let [set, get, parallel] = lookup([
                b"openblas_set_num_threads\0",
                b"openblas_get_num_threads\0",
                b"openblas_get_parallel\0",
            ]);
            if let Some(set) = some(set) {
                let parallel = some(parallel).map(|p| transmute::<*mut c_void, GetIntFn>(p));
                if parallel.is_some_and(|parallel| parallel() == OPENMP) {
                    return NONE;
                }
                return BlasControl {
                    set_local: None,
                    set_global: Some(SetFn::Int(transmute::<*mut c_void, SetIntFn>(set))),
                    get: some(get).map(|p| GetFn::Int(transmute::<*mut c_void, GetIntFn>(p))),
                    name: "openblas",
                };
            }
        }
        NONE
    }

    /// "mkl" | "openblas" | "blis" | "none": which control interface was found.
    #[cfg(feature = "internals")]
    pub fn control_interface() -> &'static str {
        blas_control().name
    }

    /// Threads the BLAS would use for a call from this thread (None: unknown).
    #[cfg(feature = "internals")]
    pub fn current_threads() -> Option<usize> {
        // SAFETY: `get` was made by `blas_control` for a function of its signature
        blas_control().get.map(|g| unsafe { g.call() }.max(1) as usize)
    }

    /// Process-wide setting (OpenBLAS, BLIS): the threads holding the BLAS at one thread,
    /// and the count the solver set last (None: never, the BLAS is at `original()`).
    struct Global {
        holders: usize,
        current: Option<c_int>,
    }

    static GLOBAL: std::sync::Mutex<Global> =
        std::sync::Mutex::new(Global { holders: 0, current: None });

    impl Global {
        /// Sets the count to `n`, unless it is at `n` already.
        fn set(&mut self, set: SetFn, n: c_int) {
            if self.current.unwrap_or_else(original) != n {
                // SAFETY: `set_global` was made by `blas_control` for a function of its signature
                unsafe { set.call(n) };
                self.current = Some(n);
            }
        }
    }

    /// The count read when the solver first took a guard, which is what gets restored.
    fn original() -> c_int {
        static ORIGINAL: OnceLock<c_int> = OnceLock::new();
        // SAFETY: `get` was made by `blas_control` for a function of its signature
        *ORIGINAL
            .get_or_init(|| blas_control().get.map(|g| unsafe { g.call() }).unwrap_or(1).max(1))
    }

    enum GuardKind {
        None,
        Local(c_int),
        GlobalHold,
        GlobalAllow,
    }

    /// Restores the BLAS thread count when dropped. Not `Send`: MKL's setting is per
    /// thread, so the guard must drop on the thread that made it.
    pub struct BlasThreadsGuard(GuardKind, bool, PhantomData<*const ()>);

    impl BlasThreadsGuard {
        /// True for a guard made by `allow_threads`.
        pub fn allows_threads(&self) -> bool {
            self.1
        }
    }

    impl Drop for BlasThreadsGuard {
        fn drop(&mut self) {
            let c = blas_control();
            match self.0 {
                GuardKind::None => {}
                GuardKind::Local(prev) => {
                    if let Some(set) = c.set_local {
                        // SAFETY: `set_local` was made by `blas_control` for a function of this
                        // signature; it sets the count of the calling thread only
                        unsafe { set(prev) };
                    }
                }
                // these guards exist only if there is a `set_global`
                GuardKind::GlobalHold | GuardKind::GlobalAllow => {
                    let mut g = GLOBAL.lock().unwrap();
                    if matches!(self.0, GuardKind::GlobalHold) {
                        g.holders -= 1;
                    }
                    if g.holders == 0 {
                        g.set(c.set_global.unwrap(), original());
                    }
                }
            }
        }
    }

    /// BLAS calls from this thread run on one thread until the guard is dropped: for code
    /// that is itself one of several parallel workers, or whose BLAS calls are small.
    /// With a process-wide setting (OpenBLAS, BLIS), every thread of the process gets one
    /// BLAS thread while any guard is alive.
    pub fn hold_to_one_thread() -> BlasThreadsGuard {
        let c = blas_control();
        if let Some(set) = c.set_local {
            // SAFETY: `set_local` was made by `blas_control` for a function of this signature
            return BlasThreadsGuard(GuardKind::Local(unsafe { set(1) }), false, PhantomData);
        }
        if let Some(set) = c.set_global {
            let mut g = GLOBAL.lock().unwrap();
            g.holders += 1;
            g.set(set, 1);
            return BlasThreadsGuard(GuardKind::GlobalHold, false, PhantomData);
        }
        BlasThreadsGuard(GuardKind::None, false, PhantomData)
    }

    /// BLAS calls from this thread may use `n` threads until the guard is dropped: for one
    /// big dense front factored by the driving thread. Not nested inside `hold_to_one_thread` on the
    /// same thread. With a process-wide setting it yields to any `hold_to_one_thread` guard alive.
    pub fn allow_threads(n: usize) -> BlasThreadsGuard {
        let c = blas_control();
        let n = n.max(1) as c_int;
        if let Some(set) = c.set_local {
            // SAFETY: `set_local` was made by `blas_control` for a function of this signature
            return BlasThreadsGuard(GuardKind::Local(unsafe { set(n) }), true, PhantomData);
        }
        if let Some(set) = c.set_global {
            let mut g = GLOBAL.lock().unwrap();
            if g.holders == 0 {
                g.set(set, n);
                return BlasThreadsGuard(GuardKind::GlobalAllow, true, PhantomData);
            }
        }
        BlasThreadsGuard(GuardKind::None, true, PhantomData)
    }
}

pub use imp::*;
