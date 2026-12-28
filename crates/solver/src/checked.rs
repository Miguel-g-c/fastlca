//! The checks around the fastLCA factorization that make it safe on matrices that are not
//! what its pivot rule assumes (a dominant diagonal, see `multifrontal::small_front_lu`):
//!
//! * rows are aligned first when the diagonal is missing (a matrix assembled with rows by
//!   product and columns by process, numbered apart, has an arbitrary diagonal);
//! * solves are checked by their componentwise backward error: every column of up to four.
//!   For a batch or a dense matrix one probe solve decides whether a sample is enough. A
//!   column that fails is refined, then solved with the rows matched to large diagonal
//!   entries, then with threshold partial pivoting;
//! * a matrix that still cannot be solved, and a non-finite right-hand side, are
//!   returned as an `Error` instead of numbers.
//!
//! `Analysis` is what `Symbolic` points to and `CheckedFactorization` is what `Factorization` holds.

use crate::block_triangular::{BtfLu, BtfSymbolic};
use crate::error::{Error, NON_FINITE};
use crate::matrix::{
    BACKWARD_ERROR_ACCEPTED, BACKWARD_ERROR_TARGET, Csc, CscRef, all_finite, power_of_two_scale,
};
use crate::options::{DEFAULT_TOLERANCE, Options, Precision};
use crate::row_alignment::{align_rows, permute_rows};
use crate::threads::Threads;
use crate::tuning::Tuning;
use std::sync::Arc;

/// The multifrontal solvers keep the diagonal pivot in the small blocks too unless it has
/// canceled to rounding level (see `multifrontal::small_front_lu`).
const DIAGONAL_PIVOT_TOLERANCE: f64 = 1e-13;

/// The last rescue stage (threshold partial pivoting) measures a row whose terms are
/// smaller than this times the largest |entry| of the row times ‖x‖∞ against that floor
/// instead: pivoting leaves rounding noise in rows where the exact answer is zero, which
/// the plain measure would count as an error of 1. Every other check of a solve uses the
/// plain measure.
const RESCUE_FLOOR: f64 = 1e-10;

/// The analysis of a matrix A: its pattern, the alignment of its rows, and the analysis
/// of the factorization. It depends on the pattern of A (and, for the alignment, on the
/// values `new` saw) and is shared (`Arc`) by the factorizations made from it. Nothing
/// in it is written after it is made except the work buffers of `BtfSymbolic`.
pub(crate) struct Analysis {
    n: usize,
    /// the pattern of A: what `factor(&a)` compares its matrix with, and what the check
    /// computes residuals on
    colptr: Vec<usize>,
    rowidx: Vec<usize>,
    /// whether rows are aligned when the diagonal is missing (not for `Precision::F32`)
    aligns: bool,
    /// set when the rows were aligned: the factorization then sees M = P·A
    aligned: Option<Aligned>,
    /// the analysis of the factorization of M, taking the values in the order of A
    symbolic: Arc<BtfSymbolic>,
    /// a matrix where a product with it costs several solves: batches are sampled
    dense: bool,
}

/// The rows of A put in the order that gives M = P·A a diagonal (see `align_rows`).
struct Aligned {
    /// row i of A is row `perm[i]` of M
    perm: Vec<usize>,
    /// the row indices of M, sorted in each column (its column pointers are those of A)
    rowidx: Vec<usize>,
    /// where each value of M is in the values of A
    value_source: Vec<usize>,
}

impl Analysis {
    /// Analyzes `a`, on `threads`. `aligns`: put the rows in the order that gives a
    /// diagonal when one is missing.
    pub(crate) fn new(a: &Csc, aligns: bool, threads: &Threads) -> Result<Analysis, Error> {
        let perm = if aligns { align_rows(a.view(), false).ok().flatten() } else { None };
        // (a matrix too large for the analysis is `Error::Malformed`)
        let (aligned, symbolic) = match perm {
            Some(perm) => {
                let (m, value_source) = permute_rows(a.view(), &perm);
                let mut symbolic =
                    BtfSymbolic::new(m.view(), true, threads).map_err(Error::Malformed)?;
                symbolic.remap_sources(&value_source);
                (Some(Aligned { perm, rowidx: m.rowidx, value_source }), symbolic)
            }
            None => (None, BtfSymbolic::new(a.view(), true, threads).map_err(Error::Malformed)?),
        };
        Ok(Analysis {
            n: a.n,
            colptr: a.colptr.clone(),
            rowidx: a.rowidx.clone(),
            aligns,
            aligned,
            symbolic: Arc::new(symbolic),
            dense: a.nnz() > 64 * a.n,
        })
    }

    pub(crate) fn n(&self) -> usize {
        self.n
    }

    pub(crate) fn aligns(&self) -> bool {
        self.aligns
    }

    /// Whether `a` has the analyzed pattern: the same column pointers and row indices.
    pub(crate) fn same_pattern(&self, a: &Csc) -> bool {
        a.n == self.n && a.colptr == self.colptr && a.rowidx == self.rowidx
    }

    fn row_permutation(&self) -> Option<&[usize]> {
        self.aligned.as_ref().map(|aligned| &aligned.perm[..])
    }
}

/// A factorization and the check of its solves.
pub(crate) struct CheckedFactorization {
    analysis: Arc<Analysis>,
    factors: BtfLu,
    /// The values of M (P·A when the rows were aligned, else A) that were factorized:
    /// what the check computes residuals with. Empty when no solve is checked.
    values: Vec<f64>,
    /// why the factorization cannot be used: a singular or non-finite matrix, or a
    /// matrix `refactor` refused
    failed: Option<Error>,
    /// made when a solve with the diagonal-pivot factors could not be refined to the
    /// required accuracy: the same elimination after a maximum-product matching of the
    /// rows (stage 1), then Gilbert–Peierls with threshold partial pivoting (stage 2)
    matched: std::sync::OnceLock<Option<Box<Rescue>>>,
    pivoted: std::sync::OnceLock<Option<Box<Rescue>>>,
    /// stage solves start from (0: the factorization itself)
    stage: std::sync::atomic::AtomicUsize,
    /// consecutive solves the diagonal-pivot factors could not deliver
    misses: std::sync::atomic::AtomicUsize,
    /// right-hand sides solved since the last factorization (sampling of batches and of
    /// dense matrices)
    checked: std::sync::atomic::AtomicUsize,
    /// per direction (forward, transposed): the probe of a batch or a dense matrix, and its
    /// trust lost
    probe: [std::sync::OnceLock<bool>; 2],
    untrusted: [std::sync::atomic::AtomicBool; 2],
    /// the largest |entry| of each row of M and Mᵀ times `RESCUE_FLOOR`, made when the
    /// last rescue stage first needs them: the floor of its test, which excuses the
    /// rounding noise pivoting leaves where the exact solution is zero, not errors in
    /// entries that matter
    scale: [std::sync::OnceLock<Vec<f64>>; 2],
    /// Verify solves (`Options::check`; never with `Precision::F32`, whose solves are
    /// the factors alone). Which columns: see `solve`.
    check: bool,
    /// componentwise backward error up to which a solve is accepted without refinement
    /// (`Options::check_tolerance`)
    tolerance: f64,
    /// Scan the values and every right-hand side for NaN and infinity
    /// (`Options::check_finite`).
    check_finite: bool,
    /// threads of the factorization, for a rescue
    threads: Threads,
}

impl CheckedFactorization {
    /// A factorization of `vals`, the values of a matrix with the analyzed pattern (the
    /// caller has compared it), on `threads`. Err: the matrix cannot be factorized.
    pub(crate) fn new(
        analysis: Arc<Analysis>,
        opts: &Options,
        threads: &Threads,
        vals: &[f64],
    ) -> Result<CheckedFactorization, Error> {
        if vals.len() != analysis.rowidx.len() {
            return Err(Error::PatternMismatch);
        }
        let check = opts.check && opts.precision != Precision::F32;
        let mut kept = Vec::new();
        keep_for_the_check(&analysis, check, vals, &mut kept);
        let factors = BtfLu::with_threads(
            analysis.symbolic.clone(),
            DIAGONAL_PIVOT_TOLERANCE,
            Some(opts.precision),
            threads.clone(),
            opts.tuning,
            vals,
        );
        let tolerance = opts.effective_tolerance();
        let mut checked = CheckedFactorization {
            analysis,
            factors,
            values: kept,
            failed: None,
            matched: Default::default(),
            pivoted: Default::default(),
            stage: Default::default(),
            misses: Default::default(),
            checked: Default::default(),
            probe: Default::default(),
            untrusted: Default::default(),
            scale: Default::default(),
            check,
            tolerance,
            check_finite: opts.check_finite,
            threads: threads.clone(),
        };
        checked.usable(vals)?;
        Ok(checked)
    }

    /// Factorizes other values of the same pattern. After an error the factorization
    /// cannot be used: its solves return that error until a call succeeds.
    pub(crate) fn factor_values(&mut self, vals: &[f64]) -> Result<(), Error> {
        if vals.len() != self.analysis.rowidx.len() {
            return self.fail(Error::PatternMismatch);
        }
        keep_for_the_check(&self.analysis, self.check, vals, &mut self.values);
        self.factors.factor_values(vals);
        // the flags of the new factorization (its probe is made by the first solve that
        // samples)
        self.failed = None;
        self.matched = Default::default();
        self.pivoted = Default::default();
        self.stage = Default::default();
        self.misses = Default::default();
        self.checked = Default::default();
        self.probe = Default::default();
        self.untrusted = Default::default();
        self.scale = Default::default();
        self.usable(vals)
    }

    /// Whether the factorization just made of `vals` can be used. If not, it is left
    /// unusable with the reason. Without the scan (`check_finite` off) the pivots are
    /// still tested: a NaN that reaches one is still `NonFiniteMatrix` or `Singular`.
    fn usable(&mut self, vals: &[f64]) -> Result<(), Error> {
        if self.check_finite && !all_finite(vals) {
            return self.fail(Error::NonFiniteMatrix);
        }
        match self.factors.singular_reason() {
            Some(NON_FINITE) => self.fail(Error::NonFiniteMatrix),
            Some(why) => self.fail(Error::Singular(why.into())),
            None => Ok(()),
        }
    }

    /// Leaves the factorization unusable, with the reason.
    pub(crate) fn fail(&mut self, why: Error) -> Result<(), Error> {
        self.failed = Some(why.clone());
        Err(why)
    }

    pub(crate) fn factors(&self) -> &BtfLu {
        &self.factors
    }

    /// The matrix the factorization sees: P·A when the rows were aligned, else A, with
    /// the values that were factorized.
    fn matrix(&self) -> CscRef<'_> {
        let sym = &*self.analysis;
        CscRef {
            n: sym.n,
            colptr: &sym.colptr,
            rowidx: sym.aligned.as_ref().map_or(&sym.rowidx, |aligned| &aligned.rowidx),
            values: &self.values,
        }
    }

    /// Whether `a` is the matrix that was factorized: the analyzed pattern and the values
    /// the factors were made from. With the check on, the values are compared with the
    /// copy the check keeps, in order (a caller that keeps factors asks this before every
    /// solve, so it has to be cheap). With the check off there is no copy, and they are
    /// compared with what the factorization holds of them, through its index arrays.
    pub(crate) fn is_factor_of(&self, a: &Csc) -> bool {
        if self.failed.is_some() || !self.analysis.same_pattern(a) {
            return false;
        }
        if !self.check {
            return self.factors.holds_values(&a.values);
        }
        match &self.analysis.aligned {
            Some(aligned) => {
                aligned.value_source.iter().zip(&self.values).all(|(&p, &v)| a.values[p] == v)
            }
            None => a.values == self.values,
        }
    }

    /// A line about the factorization for reports.
    pub(crate) fn info(&self) -> String {
        let mut s = self.factors.info();
        if self.analysis.aligned.is_some() {
            s.push_str(" rows-aligned");
        }
        match self.stage.load(std::sync::atomic::Ordering::Relaxed) {
            1 => s.push_str(" rows-matched"),
            2 => s.push_str(" threshold-pivoting"),
            _ => {}
        }
        s
    }

    /// See `Factorization::column_order`.
    #[cfg(feature = "internals")]
    pub(crate) fn column_order(&self) -> Option<Vec<usize>> {
        if self.analysis.aligned.is_some() { None } else { Some(self.factors.column_order()) }
    }

    /// Refinement of x to BACKWARD_ERROR_TARGET with `solve` (accepting what it reaches when it stops
    /// improving). `floored`: with the floor of `RESCUE_FLOOR` (factors that pivot leave
    /// noise where the exact solution is zero), else the plain componentwise test.
    fn refined(
        &self,
        solve: &dyn Fn(&mut [f64]),
        m: CscRef,
        b: &[f64],
        x: &mut [f64],
        transpose: bool,
        floored: bool,
    ) -> f64 {
        let n = m.n;
        let floor = floored.then(|| {
            &self.scale[transpose as usize].get_or_init(|| {
                m.row_scale(transpose).into_iter().map(|v| v * RESCUE_FLOOR).collect()
            })[..]
        });
        let mut r = vec![0f64; n];
        let mut best = x.to_vec();
        let mut best_err = f64::INFINITY;
        for _ in 0..12 {
            let err = m.componentwise_backward_error_floored(x, b, &mut r, transpose, floor);
            if !(err < best_err) {
                break; // not improving (or non-finite): keep the best iterate
            }
            let stalled = err > 0.5 * best_err;
            best_err = err;
            best.copy_from_slice(x);
            if err <= BACKWARD_ERROR_TARGET.min(self.tolerance) || stalled {
                break;
            }
            solve(&mut r);
            x.iter_mut().zip(&r).for_each(|(xv, d)| *xv += d);
        }
        x.copy_from_slice(&best);
        best_err
    }

    /// Can the diagonal-pivot factors be trusted in this direction?
    /// One probe solve with a full right-hand side, which involves every block, per
    /// factorization.
    fn trusted(&self, m: CscRef, transpose: bool) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if self.untrusted[transpose as usize].load(Relaxed) {
            return false;
        }
        *self.probe[transpose as usize].get_or_init(|| {
            let n = m.n;
            // a demand of one unit of every product: it involves every block, and it is
            // the kind of right-hand side the factors are used for (b = M·1 instead is
            // dominated by cancellation between units and fails on sound factorizations)
            let b = vec![1f64; n];
            let mut x = b.clone();
            // through the factors as they are: refinement (mixed precision refines a
            // single right-hand side by GMRES) would hide a factorization that batches,
            // which may use other factors of the same pivots, cannot rely on
            self.factors.solve_columns(&mut x, 1, transpose, true);
            let mut r = vec![0f64; n];
            let e = m.componentwise_backward_error(&x, &b, &mut r, transpose);
            // single-precision factors: sound ones are accurate to about 1e-6 of the terms of
            // each equation, unsound ones are off by orders of magnitude
            if self.factors.is_mixed() { e <= 1e-4 } else { e <= DEFAULT_TOLERANCE }
        })
    }

    /// Checks x for op(M) x = b; refines it, and goes through the rescue stages if the
    /// diagonal-pivot factors cannot deliver. Err: the accuracy that was reached.
    fn check_one(&self, m: CscRef, b: &[f64], x: &mut [f64], transpose: bool) -> Result<(), f64> {
        use std::sync::atomic::Ordering::Relaxed;
        let n = m.n;
        let start = self.stage.load(Relaxed);
        let mut best = f64::INFINITY;
        if start == 0 {
            // plain componentwise test: these factors leave exact zeros where the demand
            // does not reach, so there is no noise to excuse
            let mut r = vec![0f64; n];
            let err = m.componentwise_backward_error(x, b, &mut r, transpose);
            if err <= self.tolerance {
                self.misses.store(0, Relaxed);
                return Ok(());
            }
            let e = self.refined(
                &|v: &mut [f64]| self.factors.solve_columns(v, 1, transpose, false),
                m,
                b,
                x,
                transpose,
                false,
            );
            if e <= BACKWARD_ERROR_ACCEPTED {
                return Ok(());
            }
            best = err.min(e);
        }
        // one odd demand must not change later answers: another stage becomes the
        // starting point only after several right-hand sides in a row needed it
        let sticky = self.misses.fetch_add(1, Relaxed) + 1 >= 3;
        if start <= 1 {
            let matched = self.matched.get_or_init(|| {
                Rescue::matched(m, &self.threads, self.factors.tuning(), &self.analysis.symbolic)
            });
            if let Some(rescue) = matched {
                x.copy_from_slice(b);
                rescue.solve(x, transpose);
                let e = self.refined(
                    &|v: &mut [f64]| rescue.solve(v, transpose),
                    m,
                    b,
                    x,
                    transpose,
                    false,
                );
                if e <= BACKWARD_ERROR_ACCEPTED {
                    if sticky {
                        self.stage.fetch_max(1, Relaxed);
                    }
                    return Ok(());
                }
                best = best.min(e);
            }
        }
        let Some(pivoted) = self.pivoted.get_or_init(|| Rescue::pivoted(m, &self.threads)) else {
            return Err(best);
        };
        if pivoted.lu.singular_reason().is_some() {
            return Err(best);
        }
        x.copy_from_slice(b);
        pivoted.solve(x, transpose);
        let e =
            self.refined(&|v: &mut [f64]| pivoted.solve(v, transpose), m, b, x, transpose, true);
        if e <= BACKWARD_ERROR_TARGET * 100.0 {
            if sticky {
                self.stage.fetch_max(2, Relaxed);
            }
            Ok(())
        } else {
            Err(best.min(e))
        }
    }
}

/// The values the check computes its residuals with, in the order of M (P·A when the rows
/// were aligned, else A): a copy of `vals` in `kept`, or nothing when no solve is checked.
/// Made before the factorization: made after it, the copy would go to new pages while
/// the pages the factorization freed are still resident, and raise the peak memory.
fn keep_for_the_check(sym: &Analysis, check: bool, vals: &[f64], kept: &mut Vec<f64>) {
    kept.clear();
    if check {
        match &sym.aligned {
            Some(aligned) => kept.extend(aligned.value_source.iter().map(|&p| vals[p])),
            None => kept.extend_from_slice(vals),
        }
    }
}

/// Largest strongly connected block the threshold-pivoting rescue is attempted on.
const PIVOTED_MAX_BLOCK: usize = 8000;

/// A second factorization of the same matrix for when the first cannot be trusted.
struct Rescue {
    perm: Option<Vec<usize>>,
    lu: BtfLu,
}

impl Rescue {
    /// Diagonal pivots after a maximum-product matching of the rows; None when the
    /// matching leaves every row in place (or does not exist).
    /// Made on threads of its own (`Threads::on_own_threads`), and then solves on `threads`. Its
    /// big fronts take their backup buffers from those of `of`, the analysis it rescues.
    fn matched(
        m: CscRef,
        threads: &Threads,
        tuning: Tuning,
        of: &BtfSymbolic,
    ) -> Option<Box<Rescue>> {
        let perm = align_rows(m, true).ok().flatten()?;
        let (permuted, _) = permute_rows(m, &perm);
        let mut lu = threads.on_own_threads(|own| {
            let mut sym = BtfSymbolic::new(permuted.view(), true, own).ok()?;
            sym.share_backups(of);
            Some(BtfLu::with_threads(
                Arc::new(sym),
                DIAGONAL_PIVOT_TOLERANCE,
                Some(Precision::F64),
                own.clone(),
                tuning,
                &permuted.values,
            ))
        })?;
        lu.set_threads(threads.clone());
        if lu.singular_reason().is_some() {
            return None;
        }
        Some(Box::new(Rescue { perm: Some(perm), lu }))
    }

    /// Gilbert–Peierls with threshold partial pivoting on every block.
    /// None when the largest cycle is beyond `PIVOTED_MAX_BLOCK`: this left-looking
    /// factorization would take tens of seconds there, and an error now is the better
    /// answer. The analysis runs on threads of its own, as many as `threads`
    /// (`Threads::on_own_threads`), the factorization on one.
    fn pivoted(m: CscRef, threads: &Threads) -> Option<Box<Rescue>> {
        let sym = threads.on_own_threads(|own| BtfSymbolic::new(m, false, own)).ok()?;
        if sym.largest_block() > PIVOTED_MAX_BLOCK {
            return None;
        }
        // (no multifrontal block: nothing the tuning sets)
        let lu = BtfLu::with_threads(
            Arc::new(sym),
            0.1,
            None,
            Threads::one(),
            Tuning::default(),
            m.values,
        );
        Some(Box::new(Rescue { perm: None, lu }))
    }

    /// One right-hand side through a rescue whose factorization is usable (`BtfLu::singular_reason`).
    fn solve(&self, x: &mut [f64], transpose: bool) {
        let n = x.len();
        match (&self.perm, transpose) {
            (Some(perm), false) => {
                let t = x.to_vec();
                for i in 0..n {
                    x[perm[i]] = t[i];
                }
                self.lu.solve_columns(x, 1, false, false);
            }
            (Some(perm), true) => {
                self.lu.solve_columns(x, 1, true, false);
                let t = x.to_vec();
                for i in 0..n {
                    x[i] = t[perm[i]];
                }
            }
            (None, _) => self.lu.solve_columns(x, 1, transpose, false),
        }
    }
}

/// Which columns of a solve are checked.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum CheckColumns {
    /// every column of up to four, a sample of a batch whose factors are trusted
    Sampled,
    /// every column whatever the trust in the factors
    Every,
    /// none: the factors alone
    None,
}

impl CheckedFactorization {
    /// Aᵀ y = c with A = Pᵀ M: y = Pᵀ z after z = M⁻ᵀ c.
    fn unpermute(&self, b: &mut [f64], n: usize, transpose: bool) {
        if let (Some(perm), true) = (self.analysis.row_permutation(), transpose) {
            let mut t = vec![0f64; n];
            for col in b.chunks_exact_mut(n) {
                for i in 0..n {
                    t[i] = col[perm[i]];
                }
                col.copy_from_slice(&t);
            }
        }
    }

    /// Solves op(A) X = B in place for the columns `b` holds (column-major, n each). What
    /// `b` holds after an error is said at each variant of `Error`.
    pub(crate) fn solve(
        &self,
        b: &mut [f64],
        transpose: bool,
        columns: CheckColumns,
    ) -> Result<(), Error> {
        let sym = &*self.analysis;
        let n = sym.n;
        if n == 0 || !b.len().is_multiple_of(n) {
            return if b.is_empty() {
                Ok(())
            } else {
                Err(Error::DimensionMismatch { expected: n, got: b.len() })
            };
        }
        let k = b.len() / n;
        if let Some(why) = &self.failed {
            b.iter_mut().for_each(|v| *v = f64::NAN);
            return Err(why.clone());
        }
        if self.check_finite && !all_finite(b) {
            let at = b.iter().position(|v| !v.is_finite()).unwrap_or(0);
            b.iter_mut().for_each(|v| *v = f64::NAN);
            return Err(Error::NonFiniteRhs { column: at / n });
        }
        if b.iter().all(|&v| v == 0.0) {
            return Ok(()); // x = 0
        }
        // P A x = P b;  Aᵀ y = c ⇔ (P A)ᵀ (P y) = c
        if let (Some(perm), false) = (sym.row_permutation(), transpose) {
            let mut t = vec![0f64; n];
            for col in b.chunks_exact_mut(n) {
                for i in 0..n {
                    t[perm[i]] = col[i];
                }
                col.copy_from_slice(&t);
            }
        }
        let unchecked = columns == CheckColumns::None || !self.check;
        // every right-hand side is solved, and checked, at a size of about 1. Two have no use
        // for it: f64 factors without the check, whose answer scales with the demand, and
        // `CheckColumns::None`, whose vectors come from an iteration and have norm 1
        let as_it_is = columns == CheckColumns::None
            || !self.check && self.factors.core_precision() == Some(Precision::F64);
        let scales: Vec<f64> =
            if as_it_is { Vec::new() } else { b.chunks_exact(n).map(power_of_two_scale).collect() };
        for (col, &scale) in b.chunks_exact_mut(n).zip(&scales) {
            if scale != 1.0 {
                col.iter_mut().for_each(|v| *v /= scale);
            }
        }
        let scale_back = |b: &mut [f64]| {
            for (col, &scale) in b.chunks_exact_mut(n).zip(&scales) {
                if scale != 1.0 {
                    col.iter_mut().for_each(|v| *v *= scale);
                }
            }
        };
        if unchecked {
            // verification off, or no check asked for (`solve_factors_only`): the solve as the
            // factorization gives it (refined in mixed precision), without the check
            self.factors.solve_columns(b, k, transpose, false);
            scale_back(b);
            self.unpermute(b, n, transpose);
            if !self.factors.has_block_refused_in_f64() {
                return Ok(());
            }
            // such a block leaves NaN in the columns it has no answer for
            let mut first = None;
            for (c, column) in b.chunks_exact_mut(n).enumerate() {
                if !all_finite(column) {
                    column.fill(f64::NAN);
                    first.get_or_insert(c);
                }
            }
            return first.map_or(Ok(()), |column| {
                Err(Error::AccuracyNotReached { column, backward_error: f64::INFINITY })
            });
        }
        let m = self.matrix();
        use std::sync::atomic::Ordering::Relaxed;
        let stage = self.stage.load(Relaxed);
        // Up to four right-hand sides: every column is checked (one product with the
        // matrix). Batches, and dense matrices where that product costs several solves:
        // a probe solve with a full right-hand side decides once per factorization and
        // direction whether the factors can be trusted. If so, a sample of the columns is
        // checked, and a single failure ends the trust: that batch and every later
        // solve are then checked in full. `CheckColumns::Every` (for a caller that keeps
        // every column for later) checks every column regardless.
        // (a tolerance below the trust level asks for refinement of every column: no sampling)
        let sample = columns == CheckColumns::Sampled
            && self.tolerance >= DEFAULT_TOLERANCE
            && (sym.dense || k > 4)
            && stage == 0
            && self.trusted(m, transpose);
        let turn = if sample { self.checked.fetch_add(k, Relaxed) } else { 0 };
        // (sparse: one column in 16 and the first of every batch; dense: one in 256, the
        // product with the matrix costs as much as many solves there)
        let every = if sym.dense { 256 } else { 16 };
        let pick = |c: usize| (!sym.dense && c == 0) || (turn + c).is_multiple_of(every);
        let rhs: Vec<f64> = b.to_vec();
        if stage == 0 {
            self.factors.solve_columns(b, k, transpose, false);
        }
        let mut failing_columns: Vec<usize> = Vec::new();
        if stage > 0 {
            failing_columns.extend(0..k);
        } else if sample {
            for c in 0..k {
                let x_column = &b[c * n..(c + 1) * n];
                if !all_finite(x_column) {
                    failing_columns.push(c);
                } else if pick(c) {
                    let mut r = vec![0f64; n];
                    if m.componentwise_backward_error(
                        x_column,
                        &rhs[c * n..(c + 1) * n],
                        &mut r,
                        transpose,
                    ) > self.tolerance
                    {
                        failing_columns.push(c);
                    }
                }
            }
            if !failing_columns.is_empty() {
                // the trust is gone: this batch and every later solve are checked in full
                self.untrusted[transpose as usize].store(true, Relaxed);
                failing_columns = m
                    .componentwise_backward_errors(b, &rhs, k, transpose)
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| !(**e <= self.tolerance))
                    .map(|(c, _)| c)
                    .collect();
            }
        } else if k > 1 && self.tolerance < DEFAULT_TOLERANCE {
            // a tight tolerance on a batch: refinement of all columns that need it at
            // once (one batched solve per round) instead of one column at a time
            let mut residuals = vec![0f64; n * k];
            let mut errors = m.componentwise_backward_errors_with_residual(
                b,
                &rhs,
                k,
                transpose,
                Some(&mut residuals),
            );
            for _ in 0..3 {
                let todo: Vec<usize> = (0..k)
                    .filter(|&c| errors[c] > self.tolerance && errors[c].is_finite())
                    .collect();
                if todo.is_empty() {
                    break;
                }
                let mut d = vec![0f64; n * todo.len()];
                for (t, &c) in todo.iter().enumerate() {
                    d[t * n..(t + 1) * n].copy_from_slice(&residuals[c * n..(c + 1) * n]);
                }
                self.factors.solve_columns(&mut d, todo.len(), transpose, false);
                let before = b.to_vec();
                for (t, &c) in todo.iter().enumerate() {
                    b[c * n..(c + 1) * n]
                        .iter_mut()
                        .zip(&d[t * n..(t + 1) * n])
                        .for_each(|(x, dx)| *x += dx);
                }
                let prev = errors.clone();
                errors = m.componentwise_backward_errors_with_residual(
                    b,
                    &rhs,
                    k,
                    transpose,
                    Some(&mut residuals),
                );
                // a column that got worse keeps its earlier iterate and is done
                let mut improved = false;
                for &c in &todo {
                    if !(errors[c] < prev[c]) {
                        b[c * n..(c + 1) * n].copy_from_slice(&before[c * n..(c + 1) * n]);
                        errors[c] = if prev[c] <= BACKWARD_ERROR_ACCEPTED { 0.0 } else { prev[c] };
                    } else {
                        improved = true;
                        if errors[c] > 0.5 * prev[c] && errors[c] <= BACKWARD_ERROR_ACCEPTED {
                            errors[c] = 0.0; // no longer improving: as far as these factors go
                        }
                    }
                }
                if !improved {
                    break;
                }
            }
            // what is left above the acceptance level goes through the rescue stages
            failing_columns.extend(
                (0..k).filter(|&c| !(errors[c] <= self.tolerance.max(BACKWARD_ERROR_ACCEPTED))),
            );
            if failing_columns.is_empty() {
                self.misses.store(0, Relaxed);
            }
        } else {
            let errors = if k == 1 {
                let mut r = vec![0f64; n];
                vec![m.componentwise_backward_error(&b[..n], &rhs[..n], &mut r, transpose)]
            } else {
                m.componentwise_backward_errors(b, &rhs, k, transpose)
            };
            failing_columns.extend(
                errors.iter().enumerate().filter(|(_, e)| !(**e <= self.tolerance)).map(|(c, _)| c),
            );
            if failing_columns.is_empty() {
                self.misses.store(0, Relaxed);
            }
        }
        // (the columns that failed, in increasing order: the first is the one reported)
        let mut failed: Option<Error> = None;
        for c in failing_columns {
            let rhs_column = &rhs[c * n..(c + 1) * n];
            let x_column = &mut b[c * n..(c + 1) * n];
            if rhs_column.iter().all(|&v| v == 0.0) {
                x_column.iter_mut().for_each(|v| *v = 0.0);
                continue;
            }
            if let Err(reached) = self.check_one(m, rhs_column, x_column, transpose) {
                x_column.iter_mut().for_each(|v| *v = f64::NAN);
                failed.get_or_insert(Error::AccuracyNotReached {
                    column: c,
                    backward_error: reached,
                });
            }
        }
        scale_back(b);
        // an answer of about 1 passed the check, and its size for this demand can still be
        // beyond the range of f64
        for (c, column) in b.chunks_exact_mut(n).enumerate() {
            if scales[c] > 1.0 && !all_finite(column) {
                column.fill(f64::NAN);
                let earlier =
                    matches!(failed, Some(Error::AccuracyNotReached { column, .. }) if column <= c);
                if !earlier {
                    let backward_error = f64::INFINITY;
                    failed = Some(Error::AccuracyNotReached { column: c, backward_error });
                }
            }
        }
        self.unpermute(b, n, transpose);
        failed.map_or(Ok(()), Err)
    }
}

#[cfg(test)]
mod tests;
