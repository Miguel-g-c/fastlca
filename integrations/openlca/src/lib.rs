//! A library that can stand in for openLCA's native library (`olca-native`). It exports the
//! JNI functions of `org.openlca.julia.Julia` that olca-core calls, with the sparse solves
//! going to the fastLCA solver instead of UMFPACK and the dense ones to the BLAS and LAPACK
//! the solver links.
//!
//! # Environment
//!
//! The library reads these environment variables once per process, on the first call that
//! needs one, in one place (`environment`), and passes options:
//!
//! | variable | what it sets |
//! |---|---|
//! | `FASTLCA_PRECISION` = f64 (default), mixed | f32 factors refined in f64 |
//! | `FASTLCA_CHECK` = 1, on, true, yes (default) or 0, off, false, no | the check of solves, unless `fastlcaSetCheck` says otherwise |
//! | `FASTLCA_CHECK_TOLERANCE` = a number, 0 or more | the tolerance of the check, unless `fastlcaSetCheckTolerance` says otherwise |
//! | `FASTLCA_NO_GMRES` | `umfSolve` never tries GMRES: it factorizes every matrix it does not hold the factors of |
//! | `FASTLCA_ONE_SHOT_SOLVE_THREADS` = a count | threads of `umfSolve`: its GMRES and factorization (not set: 1; 0: every core) |
//! | `FASTLCA_ANALYSIS_THREADS` = a count | threads of the analyses of `umfSolve` and of the factorizations (`CacheConfig::analysis_threads`); not set, or 0: every core. 1 is the setting for a comparison at equal threads with UMFPACK or KLU, which analyze on one |
//! | `FASTLCA_TUNE_ALLOCATOR` = 1, on, true, yes or 0, off, false, no (default) | the first sparse call tunes glibc's allocator for the whole process (Linux; `platform::tune_allocator`) |
//! | `FASTLCA_NO_BLAS_THREAD_CONTROL` | the thread count of the BLAS is left to the host process (OpenBLAS, MKL, BLIS) |
//!
//! An empty value is the default. Any other value, such as `FASTLCA_PRECISION=Mixed`, makes every
//! call that needs the settings throw, with the name of the variable and what it takes. (The
//! two that start with `FASTLCA_NO_` take no value: they count when they are set.)
//!
//! The analysis of a sparsity pattern gives the same result with any thread count, so
//! `FASTLCA_ANALYSIS_THREADS` changes no answer. What it costs: once a matrix of more
//! than 2²⁰ entries (a dense input-output table) was analyzed, the library keeps an idle
//! pool of that many threads until the cache is cleared (`fastlcaSetCheck`,
//! `fastlcaSetCheckTolerance`).
//! Results with different `FASTLCA_ONE_SHOT_SOLVE_THREADS` can differ in the last bits, and by
//! more in mixed precision, and so can results with 0 on machines with different core counts;
//! the same count gives the same bits on every run of the same sequence of calls (solves from
//! several threads at once on one factorization are not one sequence: see the solver's docs,
//! "Threads").

// The exported functions are entry points of the JVM. The pointers are the ones it passes, valid
// for the call, and Java's declarations (java/org/openlca/julia/Julia.java) are the contract.
#![allow(unsafe_code, clippy::undocumented_unsafe_blocks, clippy::missing_safety_doc)]

// The heap of Windows gives every big block back to the system when it is freed, and mimalloc
// keeps it for the next factorization. Only this library's own allocations go through it.
#[cfg(windows)]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use fastlca_solver::{Cache, CacheConfig, Csc, Factorization, Gmres, Options, Precision};
use jni_sys::{JNIEnv, jclass, jdouble, jdoubleArray, jint, jintArray, jlong};
use std::os::raw::{c_char, c_int};

// ------------------------------------------------------------------ panics and errors

/// Runs `f`; a panic inside it (which must not unwind into the JVM: that aborts the
/// process) becomes a `java.lang.RuntimeException` with the panic message, and `default`
/// is returned. Invalid arguments and singular matrices are reported the same way.
fn catch_panic<R>(env: *mut JNIEnv, default: R, f: impl FnOnce() -> R) -> R {
    // errors are raised as panics and reported to Java: keep them off stderr
    static QUIET: std::sync::Once = std::sync::Once::new();
    QUIET.call_once(|| std::panic::set_hook(Box::new(|_| {})));
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(e) => {
            let msg = e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "internal error".into());
            unsafe { throw(env, &msg) };
            default
        }
    }
}

unsafe fn throw(env: *mut JNIEnv, msg: &str) {
    unsafe {
        if env.is_null() || (**env).ExceptionCheck.unwrap()(env) != 0 {
            return;
        }
        let cls = (**env).FindClass.unwrap()(env, c"java/lang/RuntimeException".as_ptr());
        if !cls.is_null() {
            let text =
                std::ffi::CString::new(format!("fastLCA: {}", msg.replace('\0', " "))).unwrap();
            (**env).ThrowNew.unwrap()(env, cls, text.as_ptr());
        }
    }
}

// ------------------------------------------------------------------ JNI helpers

unsafe fn read_int_array(env: *mut JNIEnv, a: jintArray) -> Vec<i32> {
    unsafe {
        assert!(!a.is_null(), "null array argument");
        let n = (**env).GetArrayLength.unwrap()(env, a) as usize;
        let mut v = vec![0i32; n];
        (**env).GetIntArrayRegion.unwrap()(env, a, 0, n as i32, v.as_mut_ptr());
        v
    }
}

unsafe fn read_double_array(env: *mut JNIEnv, a: jdoubleArray) -> Vec<f64> {
    unsafe {
        assert!(!a.is_null(), "null array argument");
        let n = (**env).GetArrayLength.unwrap()(env, a) as usize;
        let mut v = vec![0f64; n];
        (**env).GetDoubleArrayRegion.unwrap()(env, a, 0, n as i32, v.as_mut_ptr());
        v
    }
}

/// Panics when `a` has no room for `length` values.
unsafe fn assert_room(env: *mut JNIEnv, a: jdoubleArray, length: usize) {
    assert!(!a.is_null(), "null array argument");
    let n = unsafe { (**env).GetArrayLength.unwrap()(env, a) } as usize;
    assert!(n >= length, "result array too short: {n} < {length}");
}

unsafe fn write_double_array(env: *mut JNIEnv, a: jdoubleArray, v: &[f64]) {
    unsafe {
        assert_room(env, a, v.len());
        (**env).SetDoubleArrayRegion.unwrap()(env, a, 0, v.len() as i32, v.as_ptr())
    }
}

// ------------------------------------------------------------------ what the library keeps

/// What the library reads from the environment (the table at the top of this file).
struct Env {
    /// FASTLCA_PRECISION: the precision of the factors of the sparse calls.
    precision: Precision,
    /// The check of solves when the host did not set it: FASTLCA_CHECK, else on.
    check: bool,
    /// The tolerance of the check when the host did not set it: FASTLCA_CHECK_TOLERANCE.
    tolerance: Option<f64>,
    /// Whether a one-shot solve may try GMRES before it factorizes: not with
    /// FASTLCA_NO_GMRES.
    gmres: Gmres,
    /// FASTLCA_ONE_SHOT_SOLVE_THREADS: threads of a one-shot solve (its GMRES and factorization; 0 is
    /// every core), else 1.
    threads: usize,
    /// FASTLCA_ANALYSIS_THREADS: threads of the analyses; not set: 0, every core.
    analysis_threads: usize,
    /// Whether glibc's allocator is tuned before the first factorization:
    /// FASTLCA_TUNE_ALLOCATOR, else not.
    tune_allocator: bool,
    /// FASTLCA_NO_BLAS_THREAD_CONTROL: the solver neither reads nor sets the thread count of the BLAS.
    disable_blas_thread_control: bool,
}

impl Env {
    /// The settings that `get` gives, by name. Err: a variable has a value it doesn't take. A
    /// default in its place would answer with other settings than the ones asked for.
    fn read(get: impl Fn(&str) -> Option<String>) -> Result<Env, String> {
        let value = |name: &str| get(name).filter(|v| !v.trim().is_empty());
        let switch = |name: &str, default: bool| match value(name) {
            None => Ok(default),
            Some(v) => match v.trim().to_lowercase().as_str() {
                "1" | "on" | "true" | "yes" => Ok(true),
                "0" | "off" | "false" | "no" => Ok(false),
                _ => Err(wrong_value(name, &v, "1, on, true, yes, 0, off, false, no")),
            },
        };
        let threads = |name: &str, default: usize| match value(name) {
            None => Ok(default),
            Some(v) => v
                .trim()
                .parse()
                .map_err(|_| wrong_value(name, &v, "a number of threads, or 0 for every core")),
        };
        Ok(Env {
            precision: match value("FASTLCA_PRECISION") {
                None => Precision::F64,
                Some(v) => match v.trim() {
                    "f64" => Precision::F64,
                    "mixed" => Precision::Mixed,
                    _ => return Err(wrong_value("FASTLCA_PRECISION", &v, "f64, mixed")),
                },
            },
            check: switch("FASTLCA_CHECK", true)?,
            tolerance: match value("FASTLCA_CHECK_TOLERANCE") {
                None => None,
                Some(v) => match v.trim().parse::<f64>() {
                    Ok(t) if t.is_finite() && t >= 0.0 => Some(t),
                    _ => {
                        let takes = "a number, 0 or more";
                        return Err(wrong_value("FASTLCA_CHECK_TOLERANCE", &v, takes));
                    }
                },
            },
            gmres: if get("FASTLCA_NO_GMRES").is_some() { Gmres::Off } else { Gmres::Auto },
            threads: threads("FASTLCA_ONE_SHOT_SOLVE_THREADS", 1)?,
            analysis_threads: threads("FASTLCA_ANALYSIS_THREADS", 0)?,
            tune_allocator: switch("FASTLCA_TUNE_ALLOCATOR", false)?,
            disable_blas_thread_control: get("FASTLCA_NO_BLAS_THREAD_CONTROL").is_some(),
        })
    }
}

fn wrong_value(name: &str, value: &str, takes: &str) -> String {
    format!("the environment variable {name} is \"{value}\", and it takes: {takes}")
}

/// The environment of the process, read once, on first use. Nothing else in the library
/// reads it, and the solver reads none. With a wrong value every call panics, which
/// `catch_panic` turns into a Java exception.
fn environment() -> &'static Env {
    static V: std::sync::OnceLock<Env> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let get = |name: &str| std::env::var_os(name).map(|v| v.to_string_lossy().into_owned());
        Env::read(get).unwrap_or_else(|why| panic!("{why}"))
    })
}

/// The analyses and the factors kept between calls. The solver has no cache of its own.
fn cache() -> &'static Cache {
    static V: std::sync::OnceLock<Cache> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        Cache::with_config(
            CacheConfig::new()
                .gmres(environment().gmres)
                .analysis_threads(environment().analysis_threads),
        )
    })
}

/// The check of solves as `fastlcaSetCheck` set it: 0 not set, 1 on, 2 off.
static CHECK: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The bits of the tolerance `fastlcaSetCheckTolerance` set; `u64::MAX`: not set.
static TOLERANCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// The options of the factorizations and solves made from now on: the check and its
/// tolerance as the host set them, else as the environment says (`Env`), else the
/// defaults of the solver.
fn options(precision: Precision) -> Options {
    use std::sync::atomic::Ordering::Relaxed;
    let (env_check, env_tol) = (environment().check, environment().tolerance);
    let opts = Options::new(precision).check(match CHECK.load(Relaxed) {
        1 => true,
        2 => false,
        _ => env_check,
    });
    match (TOLERANCE.load(Relaxed), env_tol) {
        (u64::MAX, None) => opts,
        (u64::MAX, Some(tol)) => opts.check_tolerance(tol),
        (bits, _) => opts.check_tolerance(f64::from_bits(bits)),
    }
}

// ------------------------------------------------------------------ sparse

/// The precision of the sparse calls. Every factorization and one-shot solve asks
/// here first, so the first call also sets up the process, before any factorization.
fn precision() -> Precision {
    static SETUP: std::sync::Once = std::sync::Once::new();
    // (outside `call_once`: after a panic in there, the next call reports that panic and not
    // the wrong setting)
    let environment = environment();
    SETUP.call_once(|| {
        // Linux/glibc, when asked: keep freed fronts in the heap (see platform.rs)
        if environment.tune_allocator {
            fastlca_solver::platform::tune_allocator();
        }
        // a host that sets the threads of its BLAS itself
        if environment.disable_blas_thread_control {
            fastlca_solver::platform::disable_blas_thread_control();
        }
    });
    environment.precision
}

fn csc_from_java(n: i32, java_colptr: &[i32], java_rowidx: &[i32], vals: Vec<f64>) -> Csc {
    assert!(n >= 0, "negative matrix dimension");
    let n = n as usize;
    assert!(java_colptr.len() > n, "column pointer array shorter than n + 1");
    assert!(
        java_colptr[0] == 0 && java_colptr[..=n].windows(2).all(|w| w[0] <= w[1]),
        "column pointers are not non-decreasing from 0"
    );
    let colptr: Vec<usize> = java_colptr[..=n].iter().map(|&x| x as usize).collect();
    let nnz = colptr[n];
    assert!(
        java_rowidx.len() >= nnz && vals.len() >= nnz,
        "row index or value array shorter than the number of entries"
    );
    assert!(
        java_rowidx[..nnz].iter().all(|&i| i >= 0 && (i as usize) < n),
        "row index out of range"
    );
    let rowidx: Vec<usize> = java_rowidx[..nnz].iter().map(|&x| x as usize).collect();
    let sorted = (0..n).all(|j| rowidx[colptr[j]..colptr[j + 1]].windows(2).all(|w| w[0] < w[1]));
    if sorted {
        return Csc::new(n, colptr, rowidx, vals[..nnz].to_vec())
            .unwrap_or_else(|why| panic!("{why}"));
    }
    let mut t = Vec::with_capacity(nnz);
    for j in 0..n {
        for p in colptr[j]..colptr[j + 1] {
            t.push((rowidx[p], j, vals[p]));
        }
    }
    Csc::from_triplets(n, t)
}

/// The factorization of `a`. An error of the solver is raised as a panic (see `catch_panic`).
fn factorize(a: Csc) -> Factorization {
    // the symbolic analysis is reused for matrices with the same pattern
    let made = cache().analyze(&a, &options(precision())).and_then(|(sym, _)| sym.factor(&a));
    made.unwrap_or_else(|why| panic!("{why}"))
}

unsafe fn sparse_from_java(
    env: *mut JNIEnv,
    n: jint,
    colptr: jintArray,
    rowidx: jintArray,
    values: jdoubleArray,
) -> Factorization {
    unsafe {
        let a = csc_from_java(
            n,
            &read_int_array(env, colptr),
            &read_int_array(env, rowidx),
            read_double_array(env, values),
        );
        factorize(a)
    }
}

unsafe fn solve_into(env: *mut JNIEnv, f: &Factorization, b: jdoubleArray, x: jdoubleArray) {
    unsafe {
        let mut rhs = read_double_array(env, b);
        assert!(rhs.len() >= f.n(), "right-hand side shorter than n");
        rhs.truncate(f.n());
        if let Err(why) = f.solve(&mut rhs) {
            panic!("{why}");
        }
        write_double_array(env, x, &rhs);
    }
}

/// Solve A x = b in one shot (factorize, solve, free).
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_openlca_julia_Julia_umfSolve(
    env: *mut JNIEnv,
    _c: jclass,
    n: jint,
    colptr: jintArray,
    rowidx: jintArray,
    values: jdoubleArray,
    b: jdoubleArray,
    x: jdoubleArray,
) {
    catch_panic(env, (), move || unsafe {
        let options = options(precision()).threads(environment().threads);
        // one-shot: GMRES without factorization when it converges fast, else LU
        let a = csc_from_java(
            n,
            &read_int_array(env, colptr),
            &read_int_array(env, rowidx),
            read_double_array(env, values),
        );
        let mut rhs = read_double_array(env, b);
        assert!(rhs.len() >= a.n(), "right-hand side shorter than n");
        rhs.truncate(a.n());
        if let Err(why) = cache().solve_once(&a, &mut rhs, &options, false) {
            panic!("{why}");
        }
        write_double_array(env, x, &rhs);
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_openlca_julia_Julia_solveSparse(
    env: *mut JNIEnv,
    c: jclass,
    n: jint,
    colptr: jintArray,
    rowidx: jintArray,
    values: jdoubleArray,
    b: jdoubleArray,
    x: jdoubleArray,
) {
    catch_panic(env, (), move || unsafe {
        Java_org_openlca_julia_Julia_umfSolve(env, c, n, colptr, rowidx, values, b, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_openlca_julia_Julia_umfFactorize(
    env: *mut JNIEnv,
    _c: jclass,
    n: jint,
    colptr: jintArray,
    rowidx: jintArray,
    values: jdoubleArray,
) -> jlong {
    catch_panic(env, 0, move || unsafe {
        Box::into_raw(Box::new(sparse_from_java(env, n, colptr, rowidx, values))) as jlong
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_openlca_julia_Julia_createSparseFactorization(
    env: *mut JNIEnv,
    c: jclass,
    n: jint,
    colptr: jintArray,
    rowidx: jintArray,
    values: jdoubleArray,
) -> jlong {
    catch_panic(env, 0, move || unsafe {
        Java_org_openlca_julia_Julia_umfFactorize(env, c, n, colptr, rowidx, values)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_openlca_julia_Julia_umfSolveFactorized(
    env: *mut JNIEnv,
    _c: jclass,
    ptr: jlong,
    b: jdoubleArray,
    x: jdoubleArray,
) -> jlong {
    catch_panic(env, 0, move || unsafe {
        assert!(ptr != 0, "null factorization");
        solve_into(env, &*(ptr as *const Factorization), b, x);
        0
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_openlca_julia_Julia_solveSparseFactorization(
    env: *mut JNIEnv,
    _c: jclass,
    ptr: jlong,
    b: jdoubleArray,
    x: jdoubleArray,
) {
    catch_panic(env, (), move || unsafe {
        assert!(ptr != 0, "null factorization");
        solve_into(env, &*(ptr as *const Factorization), b, x);
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_openlca_julia_Julia_umfDispose(
    env: *mut JNIEnv,
    _c: jclass,
    ptr: jlong,
) {
    catch_panic(env, (), move || {
        if ptr != 0 {
            drop(unsafe { Box::from_raw(ptr as *mut Factorization) });
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_openlca_julia_Julia_destroySparseFactorization(
    env: *mut JNIEnv,
    c: jclass,
    ptr: jlong,
) {
    catch_panic(env, (), move || unsafe { Java_org_openlca_julia_Julia_umfDispose(env, c, ptr) })
}

// ------------------------------------------------------------------ dense (BLAS and LAPACK)

unsafe extern "C" {
    fn dgesv_(
        n: *const c_int,
        nrhs: *const c_int,
        a: *mut f64,
        lda: *const c_int,
        ipiv: *mut c_int,
        b: *mut f64,
        ldb: *const c_int,
        info: *mut c_int,
    );
    fn dgetrf_(
        m: *const c_int,
        n: *const c_int,
        a: *mut f64,
        lda: *const c_int,
        ipiv: *mut c_int,
        info: *mut c_int,
    );
    fn dgetrs_(
        trans: *const c_char,
        n: *const c_int,
        nrhs: *const c_int,
        a: *const f64,
        lda: *const c_int,
        ipiv: *const c_int,
        b: *mut f64,
        ldb: *const c_int,
        info: *mut c_int,
    );
    fn cblas_dgemm(
        order: c_int,
        ta: c_int,
        tb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f64,
        a: *const f64,
        lda: c_int,
        b: *const f64,
        ldb: c_int,
        beta: f64,
        c: *mut f64,
        ldc: c_int,
    );
    fn cblas_dgemv(
        order: c_int,
        ta: c_int,
        m: c_int,
        n: c_int,
        alpha: f64,
        a: *const f64,
        lda: c_int,
        x: *const f64,
        incx: c_int,
        beta: f64,
        y: *mut f64,
        incy: c_int,
    );
}
const COL_MAJOR: c_int = 102;
const NO_TRANS: c_int = 111;

/// The number of values of a rows × columns matrix. Panics for a negative size.
fn dense_length(rows: jint, columns: jint) -> usize {
    assert!(rows >= 0 && columns >= 0, "negative matrix dimension");
    rows as usize * columns as usize
}

/// C := A * B (column-major, A rowsA×k, B k×colsB).
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_openlca_julia_Julia_mmult(
    env: *mut JNIEnv,
    _c: jclass,
    rows_a: jint,
    cols_b: jint,
    k: jint,
    a: jdoubleArray,
    b: jdoubleArray,
    c: jdoubleArray,
) {
    catch_panic(env, (), move || unsafe {
        let (av, bv) = (read_double_array(env, a), read_double_array(env, b));
        assert!(
            av.len() >= dense_length(rows_a, k) && bv.len() >= dense_length(k, cols_b),
            "matrix array shorter than its dimensions"
        );
        assert_room(env, c, dense_length(rows_a, cols_b));
        let mut cv = vec![0f64; dense_length(rows_a, cols_b)];
        // (an empty product is zero, and Accelerate ends the process on a matrix without rows)
        if !cv.is_empty() && k > 0 {
            cblas_dgemm(
                COL_MAJOR,
                NO_TRANS,
                NO_TRANS,
                rows_a,
                cols_b,
                k,
                1.0,
                av.as_ptr(),
                rows_a,
                bv.as_ptr(),
                k,
                0.0,
                cv.as_mut_ptr(),
                rows_a,
            );
        }
        write_double_array(env, c, &cv);
    })
}

/// y := A * x.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_openlca_julia_Julia_mvmult(
    env: *mut JNIEnv,
    _c: jclass,
    rows_a: jint,
    cols_a: jint,
    a: jdoubleArray,
    x: jdoubleArray,
    y: jdoubleArray,
) {
    catch_panic(env, (), move || unsafe {
        let (av, xv) = (read_double_array(env, a), read_double_array(env, x));
        assert!(
            av.len() >= dense_length(rows_a, cols_a) && xv.len() >= cols_a as usize,
            "matrix or vector array shorter than its dimensions"
        );
        let mut yv = vec![0f64; rows_a as usize];
        if !yv.is_empty() && cols_a > 0 {
            cblas_dgemv(
                COL_MAJOR,
                NO_TRANS,
                rows_a,
                cols_a,
                1.0,
                av.as_ptr(),
                rows_a,
                xv.as_ptr(),
                1,
                0.0,
                yv.as_mut_ptr(),
                1,
            );
        }
        write_double_array(env, y, &yv);
    })
}

/// A X = B (dgesv): a gets the LU factors, b the solution.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_openlca_julia_Julia_solve(
    env: *mut JNIEnv,
    _c: jclass,
    n: jint,
    nrhs: jint,
    a: jdoubleArray,
    b: jdoubleArray,
) -> jint {
    catch_panic(env, -1, move || unsafe {
        let (mut av, mut bv) = (read_double_array(env, a), read_double_array(env, b));
        assert!(
            n >= 0
                && nrhs >= 0
                && av.len() >= (n as usize) * (n as usize)
                && bv.len() >= (n as usize) * (nrhs as usize),
            "array shorter than its dimensions"
        );
        let mut ipiv = vec![0 as c_int; n as usize];
        let mut info = 0;
        dgesv_(&n, &nrhs, av.as_mut_ptr(), &n, ipiv.as_mut_ptr(), bv.as_mut_ptr(), &n, &mut info);
        write_double_array(env, a, &av);
        write_double_array(env, b, &bv);
        info
    })
}

/// The inverse, written into `a`: dgetrf, then dgetrs on the identity. A singular matrix
/// returns dgetrf's info and leaves `a` as it was.
///
/// dgetri would invert in place, but arm64 OpenBLAS (0.3.26) then leaves 1e-16 where
/// the exact value is 0 or 1, and openLCA compares at 1e-16
/// (`CostsExportTest.testCostExport`); dgetrs gives the exact values there. It needs a
/// second n × n array and is slower.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_openlca_julia_Julia_invert(
    env: *mut JNIEnv,
    _c: jclass,
    n: jint,
    a: jdoubleArray,
) -> jint {
    catch_panic(env, -1, move || unsafe {
        let mut av = read_double_array(env, a);
        assert!(
            n >= 0 && av.len() >= (n as usize) * (n as usize),
            "matrix array shorter than n × n"
        );
        let mut ipiv = vec![0 as c_int; n as usize];
        let mut info = 0;
        dgetrf_(&n, &n, av.as_mut_ptr(), &n, ipiv.as_mut_ptr(), &mut info);
        if info != 0 {
            return info;
        }
        let size = n as usize;
        let mut inverse = vec![0f64; size * size];
        for i in 0..size {
            inverse[i * size + i] = 1.0;
        }
        let t = b'N' as c_char;
        dgetrs_(&t, &n, &n, av.as_ptr(), &n, ipiv.as_ptr(), inverse.as_mut_ptr(), &n, &mut info);
        write_double_array(env, a, &inverse);
        info
    })
}

struct Dense {
    n: c_int,
    lu: Vec<f64>,
    ipiv: Vec<c_int>,
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_openlca_julia_Julia_createDenseFactorization(
    env: *mut JNIEnv,
    _c: jclass,
    n: jint,
    a: jdoubleArray,
) -> jlong {
    catch_panic(env, 0, move || unsafe {
        let mut lu = read_double_array(env, a);
        assert!(
            n >= 0 && lu.len() >= (n as usize) * (n as usize),
            "matrix array shorter than n × n"
        );
        assert!(lu.iter().all(|v| v.is_finite()), "non-finite entry in the matrix");
        let mut ipiv = vec![0 as c_int; n as usize];
        let mut info = 0;
        dgetrf_(&n, &n, lu.as_mut_ptr(), &n, ipiv.as_mut_ptr(), &mut info);
        assert!(info == 0, "singular matrix (dense LU: zero pivot in column {info})");
        Box::into_raw(Box::new(Dense { n, lu, ipiv })) as jlong
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_openlca_julia_Julia_solveDenseFactorization(
    env: *mut JNIEnv,
    _c: jclass,
    ptr: jlong,
    columns: jint,
    b: jdoubleArray,
) {
    catch_panic(env, (), move || unsafe {
        assert!(ptr != 0, "null factorization");
        let f = &*(ptr as *const Dense);
        let mut bv = read_double_array(env, b);
        assert!(
            columns >= 0 && bv.len() >= (f.n as usize) * (columns as usize),
            "right-hand side array shorter than n × columns"
        );
        let mut info = 0;
        let t = b'N' as c_char;
        dgetrs_(
            &t,
            &f.n,
            &columns,
            f.lu.as_ptr(),
            &f.n,
            f.ipiv.as_ptr(),
            bv.as_mut_ptr(),
            &f.n,
            &mut info,
        );
        write_double_array(env, b, &bv);
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_openlca_julia_Julia_destroyDenseFactorization(
    env: *mut JNIEnv,
    _c: jclass,
    ptr: jlong,
) {
    catch_panic(env, (), move || {
        if ptr != 0 {
            drop(unsafe { Box::from_raw(ptr as *mut Dense) });
        }
    })
}

/// Not part of olca-native: turns fastLCA's verification of solves on or off for
/// factorizations and solves made from now on (default on, or FASTLCA_CHECK=0 in the
/// environment). Declare `public static native void fastlcaSetCheck(boolean on);` in
/// `org.openlca.julia.Julia` to call it. Off returns what the factors give, as UMFPACK
/// without refinement or KLU do: faster, and without the protection against matrices the
/// solver does not handle.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_openlca_julia_Julia_fastlcaSetCheck(
    env: *mut JNIEnv,
    _c: jclass,
    on: jni_sys::jboolean,
) {
    catch_panic(env, (), move || {
        CHECK.store(if on != 0 { 1 } else { 2 }, std::sync::atomic::Ordering::Relaxed);
        // the kept factorization of one-shot solves was made with the old setting
        cache().clear();
    })
}

/// Not part of olca-native: the tolerance of fastLCA's verification for factorizations and
/// solves made from now on (default 1e-10, or FASTLCA_CHECK_TOLERANCE; 1e-15 refines every solve
/// to rounding level, as UMFPACK does). Declare
/// `public static native void fastlcaSetCheckTolerance(double tol);` to call it.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_org_openlca_julia_Julia_fastlcaSetCheckTolerance(
    env: *mut JNIEnv,
    _c: jclass,
    tol: jdouble,
) {
    catch_panic(env, (), move || {
        assert!(
            tol.is_finite() && tol >= 0.0,
            "the tolerance must be a finite, non-negative number"
        );
        TOLERANCE.store(tol.to_bits(), std::sync::atomic::Ordering::Relaxed);
        cache().clear();
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use jni_sys::jarray;
    use std::cell::RefCell;
    use std::ffi::{CStr, c_void};
    use std::ptr::null_mut;

    // A Java machine that knows double arrays and exceptions. An array is a pointer to a Vec.

    thread_local!(static THROWN: RefCell<Option<String>> = const { RefCell::new(None) });

    unsafe extern "system" fn array_length(_: *mut JNIEnv, array: jarray) -> jint {
        unsafe { (*(array as *const Vec<f64>)).len() as jint }
    }
    unsafe extern "system" fn read(
        _: *mut JNIEnv,
        array: jdoubleArray,
        start: jint,
        length: jint,
        to: *mut f64,
    ) {
        let values = unsafe { &*(array as *const Vec<f64>) };
        let part = &values[start as usize..][..length as usize];
        unsafe { to.copy_from(part.as_ptr(), part.len()) }
    }
    unsafe extern "system" fn write(
        _: *mut JNIEnv,
        array: jdoubleArray,
        start: jint,
        length: jint,
        from: *const f64,
    ) {
        let values = unsafe { &mut *(array as *mut Vec<f64>) };
        let part = &mut values[start as usize..][..length as usize];
        unsafe { part.as_mut_ptr().copy_from(from, part.len()) }
    }
    unsafe extern "system" fn has_thrown(_: *mut JNIEnv) -> jni_sys::jboolean {
        THROWN.with_borrow(|thrown| thrown.is_some() as jni_sys::jboolean)
    }
    unsafe extern "system" fn find_class(_: *mut JNIEnv, _: *const c_char) -> jclass {
        std::ptr::dangling_mut::<c_void>() as jclass
    }
    unsafe extern "system" fn throw_new(_: *mut JNIEnv, _: jclass, why: *const c_char) -> jint {
        let why = unsafe { CStr::from_ptr(why) }.to_string_lossy().into_owned();
        THROWN.set(Some(why));
        0
    }

    /// Runs `call` and returns the exception it threw.
    fn exception_of(call: impl FnOnce(*mut JNIEnv)) -> Option<String> {
        let mut table: jni_sys::JNINativeInterface_ = unsafe { std::mem::zeroed() };
        table.GetArrayLength = Some(array_length);
        table.GetDoubleArrayRegion = Some(read);
        table.SetDoubleArrayRegion = Some(write);
        table.ExceptionCheck = Some(has_thrown);
        table.FindClass = Some(find_class);
        table.ThrowNew = Some(throw_new);
        let mut env: JNIEnv = &table;
        THROWN.set(None);
        call(&mut env);
        THROWN.take()
    }

    /// `mmult` for arrays of these lengths, all ones: C (every value 7 before) and the exception.
    fn product(
        (rows, columns, k): (i32, i32, i32),
        lengths: (usize, usize, usize),
    ) -> (Vec<f64>, Option<String>) {
        let (mut a, mut b) = (vec![1f64; lengths.0], vec![1f64; lengths.1]);
        let mut c = vec![7f64; lengths.2];
        let java = |v: &mut Vec<f64>| v as *mut Vec<f64> as jdoubleArray;
        let (a, b, to) = (java(&mut a), java(&mut b), java(&mut c));
        let thrown = exception_of(|env| unsafe {
            Java_org_openlca_julia_Julia_mmult(env, null_mut(), rows, columns, k, a, b, to)
        });
        (c, thrown)
    }

    /// The same for `mvmult`.
    fn product_with_vector(
        (rows, columns): (i32, i32),
        lengths: (usize, usize, usize),
    ) -> (Vec<f64>, Option<String>) {
        let (mut a, mut x) = (vec![1f64; lengths.0], vec![1f64; lengths.1]);
        let mut y = vec![7f64; lengths.2];
        let java = |v: &mut Vec<f64>| v as *mut Vec<f64> as jdoubleArray;
        let (a, x, to) = (java(&mut a), java(&mut x), java(&mut y));
        let thrown = exception_of(|env| unsafe {
            Java_org_openlca_julia_Julia_mvmult(env, null_mut(), rows, columns, a, x, to)
        });
        (y, thrown)
    }

    #[test]
    fn dense_products_are_right() {
        assert_eq!(product((2, 3, 4), (8, 12, 6)), (vec![4.0; 6], None));
        assert_eq!(product_with_vector((2, 3), (6, 3, 2)), (vec![3.0; 2], None));
    }

    fn settings(variables: &[(&str, &str)]) -> Result<Env, String> {
        Env::read(|name| {
            variables.iter().find(|(n, _)| *n == name).map(|(_, value)| value.to_string())
        })
    }

    #[test]
    fn a_setting_with_a_value_it_does_not_take_is_an_error_that_names_it() {
        for (name, value) in [
            ("FASTLCA_PRECISION", "Mixed"),
            ("FASTLCA_PRECISION", "f32"),
            ("FASTLCA_CHECK", "of"),
            ("FASTLCA_CHECK_TOLERANCE", "1e-10x"),
            ("FASTLCA_CHECK_TOLERANCE", "-1"),
            ("FASTLCA_CHECK_TOLERANCE", "NaN"),
            ("FASTLCA_ONE_SHOT_SOLVE_THREADS", "-1"),
            ("FASTLCA_ANALYSIS_THREADS", "all"),
            ("FASTLCA_TUNE_ALLOCATOR", "flase"),
        ] {
            let why = settings(&[(name, value)]).err();
            let named = why.as_ref().is_some_and(|why| why.contains(name) && why.contains(value));
            assert!(named, "{name}={value}: {why:?}");
        }
    }

    #[test]
    fn the_settings_are_what_the_variables_say() {
        let e = settings(&[]).unwrap();
        assert_eq!(e.precision, Precision::F64);
        assert!(e.check && e.tolerance.is_none() && !e.tune_allocator);
        assert!((e.threads, e.analysis_threads) == (1, 0) && matches!(e.gmres, Gmres::Auto));
        // an empty value is the default
        let e = settings(&[("FASTLCA_PRECISION", ""), ("FASTLCA_CHECK", " ")]).unwrap();
        assert!(e.precision == Precision::F64 && e.check);

        let e = settings(&[
            ("FASTLCA_PRECISION", "mixed"),
            ("FASTLCA_CHECK", "Off"),
            ("FASTLCA_CHECK_TOLERANCE", "1e-15"),
            ("FASTLCA_NO_GMRES", ""),
            ("FASTLCA_ONE_SHOT_SOLVE_THREADS", "0"),
            ("FASTLCA_ANALYSIS_THREADS", " 4 "),
            ("FASTLCA_TUNE_ALLOCATOR", "1"),
        ])
        .unwrap();
        assert_eq!(e.precision, Precision::Mixed);
        assert!(!e.check && e.tolerance == Some(1e-15) && e.tune_allocator);
        assert!((e.threads, e.analysis_threads) == (0, 4) && matches!(e.gmres, Gmres::Off));
    }

    #[test]
    fn a_dense_product_of_arrays_shorter_than_their_sizes_is_an_exception() {
        for lengths in [(7, 12, 6), (8, 11, 6), (8, 12, 5)] {
            let (c, thrown) = product((2, 3, 4), lengths);
            assert!(thrown.is_some() && c.iter().all(|&v| v == 7.0), "{lengths:?}: {thrown:?}");
        }
        for lengths in [(5, 3, 2), (6, 2, 2), (6, 3, 1)] {
            let (y, thrown) = product_with_vector((2, 3), lengths);
            assert!(thrown.is_some() && y.iter().all(|&v| v == 7.0), "{lengths:?}: {thrown:?}");
        }
        assert!(product((-1, 3, 4), (8, 12, 6)).1.is_some());
        assert!(product_with_vector((2, -3), (6, 3, 2)).1.is_some());
        // 65,537 · 65,536 is 65,536 in 32 bits
        assert!(product((65_537, 65_536, 1), (65_537, 65_536, 65_536)).1.is_some());
    }

    #[test]
    fn an_empty_dense_product_is_zero() {
        assert_eq!(product((0, 3, 2), (0, 6, 0)), (vec![], None));
        assert_eq!(product((3, 0, 2), (6, 0, 0)), (vec![], None));
        assert_eq!(product((2, 2, 0), (0, 0, 4)), (vec![0.0; 4], None));
        assert_eq!(product_with_vector((0, 3), (0, 3, 0)), (vec![], None));
        assert_eq!(product_with_vector((2, 0), (0, 0, 2)), (vec![0.0; 2], None));
    }
}
