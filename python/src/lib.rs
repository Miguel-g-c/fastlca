//! Python bindings: `factorized(A)` and the other solves for SciPy sparse matrices.
//!
//! ```python
//! import fastlca
//! solve = fastlca.factorized(technology_matrix)             # scipy sparse, any format
//! x = solve(demand)                                         # A x = b
//! lam = solve.solve(cb_rows, transpose=True)                # Aᵀ y = c, many RHS at once
//! solve.refactor(new_matrix_same_pattern)                   # Monte Carlo
//! ```
//!
//! On Linux glibc's allocator stays as it is unless the program calls `tune_allocator`.
//!
//! # Threads
//!
//! `factorized`, `solve` and `monte_carlo` take `threads`: 1 (the default), a count, or
//! -1 for every core. It is the count of the analysis, the factorization, the solves and
//! GMRES. In `monte_carlo` it is the count of the draws at a time.
//!
//! Solutions with different `threads` can differ in the last bits, and by more in mixed
//! precision (the same numbers added in another order; every result passes the same
//! check), and so can those with -1 on machines with different core counts. The scores of
//! `monte_carlo` don't depend on the count. The same count gives the same bits on every run
//! of the same sequence of calls (solves from several threads at once on one
//! factorization are not one sequence).
//! The solver's documentation ("Threads") says which steps depend on the count.

// The heap of Windows gives every big block back to the system when it is freed, and mimalloc
// keeps it for the next factorization. Only this library's own allocations go through it.
#[cfg(windows)]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use fastlca::solver::{self, Cache, Csc, Error, Factorization, Options, Precision, SolvedBy};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// The analyses and the factors this module keeps between calls (`clear_caches` empties
/// it). The solver has no cache of its own.
static CACHE: Cache = Cache::new();

/// The thread count of a `threads` argument: a count, or -1 for every core (0 for the
/// solver). 0 and other negative numbers are refused, as scikit-learn's `n_jobs`.
fn thread_count(threads: i64) -> PyResult<usize> {
    match threads {
        -1 => Ok(0),
        t if t >= 1 => Ok(usize::try_from(t).unwrap_or(usize::MAX)),
        t => Err(PyValueError::new_err(format!(
            "threads must be at least 1, or -1 for every core (got {t})"
        ))),
    }
}

fn options(
    precision: Precision,
    threads: usize,
    check: bool,
    check_tolerance: f64,
    check_finite: bool,
) -> Options {
    Options::new(precision)
        .threads(threads)
        .check(check)
        .check_tolerance(check_tolerance)
        .check_finite(check_finite)
}

fn csc_from_scipy(m: &Bound<'_, PyAny>) -> PyResult<Csc> {
    let csc = m.call_method0("tocsc")?;
    let shape: (usize, usize) = csc.getattr("shape")?.extract()?;
    if shape.0 != shape.1 {
        return Err(PyValueError::new_err("technology matrix must be square"));
    }
    let n = shape.0;
    let np = m.py().import("numpy")?;
    let as64 = |name: &str| -> PyResult<Vec<i64>> {
        let a = np.call_method1("asarray", (csc.getattr(name)?, "int64"))?;
        let a: PyReadonlyArray1<i64> = a.extract()?;
        Ok(a.as_slice()?.to_vec())
    };
    let indptr = as64("indptr")?;
    let indices = as64("indices")?;
    let kind: String = csc.getattr("dtype")?.getattr("kind")?.extract()?;
    if kind == "c" {
        return Err(PyValueError::new_err("complex matrices are not supported"));
    }
    if indptr.len() != n + 1
        || indptr[0] != 0
        || indptr.windows(2).any(|w| w[1] < w[0])
        || indptr[n] as usize != indices.len()
    {
        return Err(PyValueError::new_err("malformed sparse matrix: bad column pointers"));
    }
    if indices.iter().any(|&i| i < 0 || i as usize >= n) {
        return Err(PyValueError::new_err("malformed sparse matrix: row index out of range"));
    }
    let data = np.call_method1("asarray", (csc.getattr("data")?, "float64"))?;
    let data: PyReadonlyArray1<f64> = data.extract()?;
    let data = data.as_slice()?;
    if data.len() != indices.len() {
        return Err(PyValueError::new_err(
            "malformed sparse matrix: data and indices differ in length",
        ));
    }
    // canonical CSC (sorted, unique row indices) is taken as is; anything else is
    // normalized through triplets (duplicates summed)
    let canonical = (0..n).all(|j| {
        let (a, b) = (indptr[j] as usize, indptr[j + 1] as usize);
        indices[a..b].windows(2).all(|w| w[0] < w[1])
    });
    if canonical {
        let colptr = indptr.iter().map(|&x| x as usize).collect();
        let rowidx = indices.iter().map(|&x| x as usize).collect();
        return Csc::new(n, colptr, rowidx, data.to_vec())
            .map_err(|why| PyValueError::new_err(why.to_string()));
    }
    let mut t = Vec::with_capacity(data.len());
    for j in 0..n {
        for p in indptr[j] as usize..indptr[j + 1] as usize {
            t.push((indices[p] as usize, j, data[p]));
        }
    }
    Ok(Csc::from_triplets(n, t))
}

/// The exception for a factorization or solve that could not be trusted: `ValueError` for
/// non-finite input, `numpy.linalg.LinAlgError` for a singular or too ill-conditioned
/// matrix (and for anything else the solver refuses).
fn to_py_err(py: Python<'_>, why: Error) -> PyErr {
    let text = why.to_string();
    match why {
        Error::NonFiniteMatrix | Error::NonFiniteRhs { .. } => PyValueError::new_err(text),
        _ => {
            let made = py
                .import("numpy.linalg")
                .and_then(|m| m.getattr("LinAlgError"))
                .and_then(|cls| cls.call1((text,)));
            made.map_or_else(|import_failed| import_failed, PyErr::from_value)
        }
    }
}

/// The `precision` argument. "f32" (factors that are only a preconditioner) is accepted
/// where the caller can use one.
fn parse_precision(precision: &str, allow_f32: bool) -> PyResult<Precision> {
    match precision {
        "f64" => Ok(Precision::F64),
        "mixed" => Ok(Precision::Mixed),
        "f32" if allow_f32 => Ok(Precision::F32),
        p => Err(PyValueError::new_err(format!("unknown precision {p}"))),
    }
}

/// The `check_tolerance` argument: a finite, non-negative number.
fn valid_check_tolerance(tolerance: f64) -> PyResult<()> {
    if tolerance.is_finite() && tolerance >= 0.0 {
        return Ok(());
    }
    Err(PyValueError::new_err("check_tolerance must be a finite, non-negative number"))
}

/// A factorized technology matrix.
#[pyclass]
struct Factorized {
    lu: Factorization,
}

#[pymethods]
impl Factorized {
    /// Solve A x = b (or Aᵀ x = b). `b` is 1-D (n) or 2-D (n × k); returns the same shape.
    #[pyo3(signature = (b, transpose = false))]
    fn solve<'py>(
        &self,
        py: Python<'py>,
        b: &Bound<'py, PyAny>,
        transpose: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let n = self.lu.n();
        let np = py.import("numpy")?;
        let arr = np.call_method1("ascontiguousarray", (b, "float64"))?;
        let ndim: usize = arr.getattr("ndim")?.extract()?;
        match ndim {
            1 => {
                let v: PyReadonlyArray1<f64> = arr.extract()?;
                if v.len() != n {
                    return Err(PyValueError::new_err(format!("expected length {n}")));
                }
                let mut x = v.as_slice()?.to_vec();
                self.solve_in_place(py, &mut x, transpose)?;
                Ok(PyArray1::from_vec(py, x).into_any())
            }
            2 => {
                // column-major copy (n × k)
                let f = np.call_method1("asfortranarray", (arr,))?;
                let shape: (usize, usize) = f.getattr("shape")?.extract()?;
                if shape.0 != n {
                    return Err(PyValueError::new_err(format!("expected {n} rows")));
                }
                let k = shape.1;
                let flat = f.call_method1("ravel", ("F",))?;
                let flat: PyReadonlyArray1<f64> = flat.extract()?;
                let mut x = flat.as_slice()?.to_vec();
                self.solve_in_place(py, &mut x, transpose)?;
                let out = PyArray1::from_vec(py, x);
                let out =
                    out.reshape_with_order([n, k], numpy::npyffi::NPY_ORDER::NPY_FORTRANORDER)?;
                let out: Bound<'py, PyArray2<f64>> = out;
                Ok(out.into_any())
            }
            _ => Err(PyValueError::new_err("b must be 1-D or 2-D")),
        }
    }

    /// `solve(b)` shorthand, like the callable SciPy's `factorized` returns.
    fn __call__<'py>(&self, py: Python<'py>, b: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.solve(py, b, false)
    }

    /// New values, same sparsity pattern (Monte Carlo): numeric refactorization only.
    fn refactor(&mut self, py: Python<'_>, matrix: &Bound<'_, PyAny>) -> PyResult<()> {
        let a = csc_from_scipy(matrix)?;
        // (refused here, the factors of the matrix before stay as they are)
        if !self.lu.symbolic().same_pattern(&a) {
            return Err(PyValueError::new_err("refactor needs the same sparsity pattern"));
        }
        let lu = &mut self.lu;
        py.detach(|| lu.refactor_values(a.values())).map_err(|why| to_py_err(py, why))
    }

    /// Solve `matrix @ x = b` for a matrix with the same pattern and *perturbed* values
    /// (a Monte Carlo draw), without refactorizing: restarted GMRES preconditioned by
    /// this factorization. Returns `(x, preconditioner_solves)`; `x` is None when GMRES
    /// did not reach the backward-error target `tolerance` within
    /// `max_preconditioner_solves`.
    #[pyo3(signature = (matrix, b, tolerance = 1e-12, max_preconditioner_solves = 200))]
    fn solve_perturbed<'py>(
        &self,
        py: Python<'py>,
        matrix: &Bound<'py, PyAny>,
        b: &Bound<'py, PyAny>,
        tolerance: f64,
        max_preconditioner_solves: usize,
    ) -> PyResult<(Option<Bound<'py, PyArray1<f64>>>, usize)> {
        let a = csc_from_scipy(matrix)?;
        if !self.lu.symbolic().same_pattern(&a) {
            return Err(PyValueError::new_err("solve_perturbed needs the same sparsity pattern"));
        }
        let np = py.import("numpy")?;
        let arr = np.call_method1("ascontiguousarray", (b, "float64"))?;
        let v: PyReadonlyArray1<f64> = arr.extract()?;
        if v.len() != a.n() {
            return Err(PyValueError::new_err(format!("expected length {}", a.n())));
        }
        let rhs = v.as_slice()?.to_vec();
        if rhs.iter().any(|t| !t.is_finite()) {
            return Err(PyValueError::new_err("non-finite value in the right-hand side"));
        }
        // start from the solution with the current factors
        let mut x = rhs.clone();
        let lu = &self.lu;
        let (res, x) = py.detach(|| {
            // a start that failed, or factors that cannot be applied, is an iteration that
            // does not converge: the caller gets None and refactorizes
            let r = lu.solve(&mut x).and_then(|()| {
                lu.solve_perturbed(&a, &rhs, &mut x, tolerance, max_preconditioner_solves)
            });
            (r.unwrap_or(None), x)
        });
        Ok(match res {
            Some(it) => (Some(PyArray1::from_vec(py, x)), it + 1),
            None => (None, max_preconditioner_solves.saturating_add(1)),
        })
    }

    /// Monte Carlo in lockstep: solve `matrices[d] @ x_d = b` for a batch of draws with
    /// the same pattern, by GMRES preconditioned with this factorization, where every
    /// preconditioner application is one multi-RHS solve for all live draws (the factor
    /// is streamed once per batch step instead of once per draw). Every draw goes through
    /// the iteration of `solve_perturbed`, with its own budget of
    /// `max_preconditioner_solves`.
    /// Returns `(X (n × draws), converged: list[bool], block_applications)`.
    #[pyo3(signature = (matrices, b, tolerance = 1e-12, max_preconditioner_solves = 200))]
    fn solve_perturbed_batch<'py>(
        &self,
        py: Python<'py>,
        matrices: Vec<Bound<'py, PyAny>>,
        b: &Bound<'py, PyAny>,
        tolerance: f64,
        max_preconditioner_solves: usize,
    ) -> PyResult<(Bound<'py, PyAny>, Vec<bool>, usize)> {
        let mut mats = Vec::with_capacity(matrices.len());
        for m in &matrices {
            let a = csc_from_scipy(m)?;
            if !self.lu.symbolic().same_pattern(&a) {
                return Err(PyValueError::new_err(
                    "solve_perturbed_batch needs the same sparsity pattern",
                ));
            }
            mats.push(a);
        }
        if mats.is_empty() {
            return Err(PyValueError::new_err("no matrices"));
        }
        let n = self.lu.n();
        let np = py.import("numpy")?;
        let arr = np.call_method1("ascontiguousarray", (b, "float64"))?;
        let v: PyReadonlyArray1<f64> = arr.extract()?;
        if v.len() != n {
            return Err(PyValueError::new_err(format!("expected length {n}")));
        }
        let rhs = v.as_slice()?.to_vec();
        if rhs.iter().any(|t| !t.is_finite()) {
            return Err(PyValueError::new_err("non-finite value in the right-hand side"));
        }
        let lu = &self.lu;
        let (xs, ok, apps) = py.detach(|| {
            let mut x0 = rhs.clone();
            let start = lu.solve(&mut x0);
            let mut xs: Vec<Vec<f64>> = vec![x0; mats.len()];
            // (as in `solve_perturbed`: a failure is a batch in which no draw converged)
            let (apps, ok) = start
                .and_then(|()| {
                    lu.solve_perturbed_batch(
                        &mats,
                        &rhs,
                        &mut xs,
                        tolerance,
                        max_preconditioner_solves,
                    )
                })
                .unwrap_or_else(|_| (0, vec![false; mats.len()]));
            (xs, ok, apps + 1)
        });
        let d = xs.len();
        let flat: Vec<f64> = xs.into_iter().flatten().collect();
        let out = PyArray1::from_vec(py, flat);
        let out: Bound<'py, PyArray2<f64>> =
            out.reshape_with_order([n, d], numpy::npyffi::NPY_ORDER::NPY_FORTRANORDER)?;
        Ok((out.into_any(), ok, apps))
    }

    /// One line about the factorization, for reports: its blocks, fronts and flops. The
    /// text is not a stable format.
    #[getter]
    fn info(&self) -> String {
        self.lu.info()
    }
}

impl Factorized {
    /// The solve of `solve`, for as many columns as `x` holds; an error of the solver is
    /// the exception.
    fn solve_in_place(&self, py: Python<'_>, x: &mut [f64], transpose: bool) -> PyResult<()> {
        let lu = &self.lu;
        py.detach(|| if transpose { lu.solve_transposed(x) } else { lu.solve(x) })
            .map_err(|why| to_py_err(py, why))
    }
}

/// Factorize a square scipy.sparse technology matrix.
/// precision: "f64" (default), "mixed" (f32 factors + f64 iterative refinement), or
/// "f32" (f32 factors only: a preconditioner for `solve_perturbed`/GMRES-IR; plain
/// `solve` is then accurate to single precision only).
#[pyfunction]
///
/// check (default True): solves are verified with one product with the matrix
/// (componentwise backward error), refined if needed, retried with fallback factorizations,
/// and an error is raised if the accuracy cannot be reached. Of a batch of more than four
/// columns, and of the solves of a matrix with more than 64 entries per column, a sample is
/// verified once the factors passed a probe. check=False returns what the factors give, as
/// KLU does: faster on a single solve, and right on matrices the solver is known to handle
/// (a dominant reference product on every diagonal entry, as in process databases). It
/// gives up the protection against matrices it does not handle: finite, plausible, wrong
/// numbers are then possible.
/// Singular and non-finite input is reported either way.
///
/// check_tolerance (default 1e-10): the componentwise
/// backward error max |r_i| / (|A||x| + |b|)_i a solve must reach without refinement. The
/// default leaves the solve of the factors as it is when it passes.
/// check_tolerance=1e-15 refines every solve to rounding level, the accuracy UMFPACK
/// delivers, for one more solve and two more products with the matrix.
///
/// check_finite (default True): the matrix and every right-hand side are scanned for NaN
/// and infinity, which raise ValueError. check_finite=False skips the scans, for a caller
/// that knows its values are finite (as SciPy's check_finite), except in
/// `solve_perturbed` and `solve_perturbed_batch`, which always scan. A NaN or an infinity
/// is then not reported as such: it may raise another error, or give NaN in the solution.
///
/// threads (default 1): threads of the analysis, the factorization and the solves; -1 for
/// every core. Results with different counts can differ in the last bits, and by more in mixed
/// precision; the same count gives the same bits on every run of the same sequence of calls.
#[pyo3(signature = (matrix, precision = "f64", threads = 1, check = true, check_tolerance = 1e-10, check_finite = true))]
fn factorized(
    py: Python<'_>,
    matrix: &Bound<'_, PyAny>,
    precision: &str,
    threads: i64,
    check: bool,
    check_tolerance: f64,
    check_finite: bool,
) -> PyResult<Factorized> {
    valid_check_tolerance(check_tolerance)?;
    let a = csc_from_scipy(matrix)?;
    let precision = parse_precision(precision, true)?;
    let threads = thread_count(threads)?;
    let opts = options(precision, threads, check, check_tolerance, check_finite);
    // the symbolic analysis is reused for matrices with the same pattern
    let lu = py.detach(|| CACHE.analyze(&a, &opts).and_then(|(sym, _)| sym.factor(&a)));
    Ok(Factorized { lu: lu.map_err(|why| to_py_err(py, why))? })
}

/// Solve A x = b once (b a 1-D vector), the cheapest way: preconditioned GMRES
/// without factorization the first time a matrix is seen (falling back to LU when it
/// would converge slowly), LU the second time, and the kept LU factors after that.
/// Returns (x, how) with how in "gmres" (no factorization), "substitution" (no
/// factorization and no iteration: the matrix has no loop, or the demand reaches none, so
/// x is substitution in supply-chain order, exact up to rounding), "new_factorization",
/// "kept_factors" (the factors of this matrix, kept from an earlier call), or "zero_rhs"
/// for a b of zeros (x = 0, nothing solved).
///
/// Only the last factorized matrix is kept: to alternate between several, call
/// `factorized` once for each.
#[pyfunction]
/// `check`: as in `factorized` (it applies when this call factorizes; a first call
/// answered by "gmres" passes GMRES's own acceptance test either way, and one answered by
/// "substitution" needs none). `check_finite`:
/// as in `factorized`, for every way of this call. `threads`: as in `factorized` (-1 for
/// every core), for GMRES too.
#[pyo3(signature = (matrix, b, precision = "mixed", threads = 1, transpose = false, check = true, check_tolerance = 1e-10, check_finite = true))]
#[allow(clippy::too_many_arguments)]
fn solve<'py>(
    py: Python<'py>,
    matrix: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    precision: &str,
    threads: i64,
    transpose: bool,
    check: bool,
    check_tolerance: f64,
    check_finite: bool,
) -> PyResult<(Bound<'py, PyAny>, &'static str)> {
    valid_check_tolerance(check_tolerance)?;
    let a = csc_from_scipy(matrix)?;
    let precision = parse_precision(precision, false)?;
    let np = py.import("numpy")?;
    let arr = np.call_method1("ascontiguousarray", (b, "float64"))?;
    let v: PyReadonlyArray1<f64> = arr.extract()?;
    if v.len() != a.n() {
        return Err(PyValueError::new_err(format!("expected a vector of length {}", a.n())));
    }
    let mut x = v.as_slice()?.to_vec();
    let threads = thread_count(threads)?;
    let opts = options(precision, threads, check, check_tolerance, check_finite);
    let via = py
        .detach(|| CACHE.solve_once(&a, &mut x, &opts, transpose))
        .map_err(|why| to_py_err(py, why))?;
    let how = match via {
        SolvedBy::Gmres => "gmres",
        SolvedBy::Substitution => "substitution",
        SolvedBy::NewFactorization => "new_factorization",
        SolvedBy::KeptFactors => "kept_factors",
        SolvedBy::ZeroRhs => "zero_rhs",
        // (`SolvedBy` is non-exhaustive: a way added in a later solver is named plainly)
        _ => "unknown",
    };
    Ok((PyArray1::from_vec(py, x).into_any(), how))
}

/// The scores; then the draws that were factorized, the products with the matrix in GMRES, the
/// seconds of the run, the draws that failed and why the first of them did.
type MonteCarloResult<'py> =
    (Bound<'py, PyArray1<f64>>, (usize, usize, f64, usize, Option<String>));

/// Monte Carlo in Rust (sampling, refill and solve): scores = weights · A(draw)⁻¹ demand.
/// `matrix`: scipy.sparse; `rows`, `cols`, `scale`: the lognormal entries of A, sampled as
/// value = matrix value · exp(scale · z), i.e. the stored value is the median.
/// Only lognormal uncertainty on A is sampled: the demand and the weights stay fixed. The
/// random streams are not NumPy's, so NumPy with the same seed draws other samples.
/// Returns (scores, (lu_fallbacks, matrix-vector products, seconds, failed_draws,
/// first_error)). A draw whose solve fails has the score NaN: failed_draws counts them, and
/// first_error says why the first one failed (None when none did). Leave them out of a mean.
/// threads (default 1): draws at a time, each on one thread; -1 for every core. The
/// scores do not depend on it. check_finite: as in `factorized`, for the solves of the
/// draws (the demand and the weights are always checked).
/// Every draw is checked against the bar of GMRES: GMRES accepts at a componentwise
/// backward error of 1e-13, and the LU of a draw it declines is refined toward 1e-13 too
/// (accepted where refinement stops improving, at most 1e-9, else the rescue stages);
/// with check=False the LU draws are not checked at all.
#[pyfunction]
#[pyo3(signature = (matrix, rows, cols, scale, demand, weights, draws, seed = 0, threads = 1, precision = "mixed", check = true, check_finite = true))]
#[allow(clippy::too_many_arguments)]
fn monte_carlo<'py>(
    py: Python<'py>,
    matrix: &Bound<'py, PyAny>,
    rows: &Bound<'py, PyAny>,
    cols: &Bound<'py, PyAny>,
    scale: &Bound<'py, PyAny>,
    demand: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    draws: usize,
    seed: u64,
    threads: i64,
    precision: &str,
    check: bool,
    check_finite: bool,
) -> PyResult<MonteCarloResult<'py>> {
    let a = csc_from_scipy(matrix)?;
    // each draw runs on one thread, and GMRES sets its own tolerance
    let tolerance = Options::default().check_tolerance;
    let opts = options(parse_precision(precision, false)?, 1, check, tolerance, check_finite);
    let np = py.import("numpy")?;
    let ints = |v: &Bound<'py, PyAny>| -> PyResult<Vec<i64>> {
        let a = np.call_method1("ascontiguousarray", (v, "int64"))?;
        let a: PyReadonlyArray1<i64> = a.extract()?;
        Ok(a.as_slice()?.to_vec())
    };
    let floats = |v: &Bound<'py, PyAny>| -> PyResult<Vec<f64>> {
        let a = np.call_method1("ascontiguousarray", (v, "float64"))?;
        let a: PyReadonlyArray1<f64> = a.extract()?;
        Ok(a.as_slice()?.to_vec())
    };
    let (rows, cols, scale, demand, weights) =
        (ints(rows)?, ints(cols)?, floats(scale)?, floats(demand)?, floats(weights)?);
    let (rows, cols, scale, demand, weights) =
        (&rows[..], &cols[..], &scale[..], &demand[..], &weights[..]);
    let threads = thread_count(threads)?;
    if scale.iter().any(|s| !s.is_finite() || *s < 0.0) {
        return Err(PyValueError::new_err("monte_carlo: scale must be finite and non-negative"));
    }
    if demand.iter().chain(weights).any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err("monte_carlo: non-finite value in demand or weights"));
    }
    if demand.len() != a.n()
        || weights.len() != a.n()
        || rows.len() != cols.len()
        || rows.len() != scale.len()
    {
        return Err(PyValueError::new_err("monte_carlo: inconsistent lengths"));
    }
    let mut index = Vec::with_capacity(rows.len());
    for (&i, &j) in rows.iter().zip(cols) {
        if i < 0 || j < 0 {
            return Err(PyValueError::new_err("monte_carlo: negative index"));
        }
        let (i, j) = (i as usize, j as usize);
        if j >= a.n() {
            return Err(PyValueError::new_err("monte_carlo: column out of range"));
        }
        let col = &a.rowidx()[a.colptr()[j]..a.colptr()[j + 1]];
        match col.binary_search(&i) {
            Ok(k) => index.push((a.colptr()[j] + k) as u32),
            Err(_) => {
                return Err(PyValueError::new_err(format!(
                    "monte_carlo: entry ({i}, {j}) is not in the matrix"
                )));
            }
        }
    }
    let mut seen = index.clone();
    seen.sort_unstable();
    if seen.windows(2).any(|w| w[0] == w[1]) {
        return Err(PyValueError::new_err("monte_carlo: an entry is listed twice"));
    }
    // the analysis from the cache of the module: a second run on the same pattern, or one
    // after `factorized`, makes none
    let run = || {
        let uncertain = fastlca::Lognormal::new(&index, scale)?;
        let (analysis, _) = CACHE.analyze(&a, &opts)?;
        fastlca::monte_carlo(&a, &uncertain, demand, weights, draws, seed, threads, &analysis)
    };
    let (scores, stats) = py.detach(run).map_err(|why| match why {
        fastlca::Error::Solver(why) => to_py_err(py, why),
        why => PyValueError::new_err(format!("monte_carlo: {why}")),
    })?;
    let first_error = stats.first_error.map(|why| why.to_string());
    let info = (stats.lu_fallbacks, stats.matvecs, stats.seconds, stats.failed_draws, first_error);
    Ok((PyArray1::from_vec(py, scores), info))
}

/// Drops what this module keeps between calls (symbolic analyses, the kept factorization,
/// the iteration plan). Results never depend on them; this only frees their memory.
#[pyfunction]
fn clear_caches() {
    CACHE.clear();
}

/// Changes glibc's malloc for the whole process, until it ends: blocks up to 32 MB come
/// from the heap rather than from mmap, the heap is not trimmed, and it grows 64 MB at a
/// time. New factorizations then reuse freed memory instead of mapping it again. Returns
/// True when the settings were applied (Linux with glibc) and False elsewhere, where
/// there is nothing to set. A second call changes nothing and returns the same.
///
/// Importing the module does not call it. It pays in a program on Linux that makes new
/// factorizations on several threads: call it once, before the first one. A refactorization
/// gains less, and solves gain nothing. The cost: the process keeps the memory it has
/// freed, so its peak memory is higher.
#[pyfunction]
fn tune_allocator() -> bool {
    solver::platform::tune_allocator()
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // the version of the workspace (Cargo.toml), which maturin also writes into the package metadata
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(factorized, m)?)?;
    m.add_function(wrap_pyfunction!(solve, m)?)?;
    m.add_function(wrap_pyfunction!(monte_carlo, m)?)?;
    m.add_function(wrap_pyfunction!(clear_caches, m)?)?;
    m.add_function(wrap_pyfunction!(tune_allocator, m)?)?;
    m.add_class::<Factorized>()?;
    Ok(())
}
