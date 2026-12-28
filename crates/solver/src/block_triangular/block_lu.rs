//! The LU of one block and its solves: the multifrontal factors when the analysis has
//! them for the block, else Gilbert–Peierls, a left-looking sparse LU.

use super::{
    Block, BlockFactors, BlockLu, BlockPattern, FactorSettings, Factors, MixedFactors,
    Multifrontal, NONE, PARALLEL_MATVEC_NNZ, Precision, SparseLu,
};
use crate::multifrontal::{MultifrontalSymbolic, factor_parallel};
use crate::threads::Threads;
use std::sync::atomic::AtomicBool;

impl<'a> Block<'a> {
    /// x (m × nrhs) := block⁻¹ x (or ⁻ᵀ).
    pub(super) fn solve_multi(
        &self,
        x: &mut [f64],
        nrhs: usize,
        transpose: bool,
        w: &mut [f64],
        unrefined: bool,
    ) {
        if let BlockLu::Multifrontal(c) = self.lu() {
            return self.multifrontal_solve(c, x, nrhs, transpose, unrefined);
        }
        let m = self.pattern.m;
        for col in 0..nrhs {
            let xc = &mut x[col * m..(col + 1) * m];
            if transpose {
                self.solve_transposed(xc, w, unrefined)
            } else {
                self.solve(xc, w, unrefined)
            }
        }
    }

    /// x := A_kk⁻¹ x, `w` is scratch of length m.
    pub(super) fn solve(&self, x: &mut [f64], w: &mut [f64], unrefined: bool) {
        let lu = match self.lu() {
            BlockLu::Multifrontal(c) => {
                return self.multifrontal_solve(c, x, 1, false, unrefined);
            }
            BlockLu::Sparse(lu) => lu,
        };
        let m = self.pattern.m;
        // (taken once, as `pattern`)
        let (lp, li, lx, up, ui, ux, pinv) =
            (&lu.lp[..], &lu.li[..], &lu.lx[..], &lu.up[..], &lu.ui[..], &lu.ux[..], &lu.pinv[..]);
        for i in 0..m {
            w[pinv[i]] = x[i];
        }
        for k in 0..m {
            let wk = w[k];
            if wk != 0.0 {
                for q in lp[k] + 1..lp[k + 1] {
                    w[li[q]] -= lx[q] * wk;
                }
            }
        }
        for k in (0..m).rev() {
            let d = up[k + 1] - 1;
            let wk = w[k] / ux[d];
            w[k] = wk;
            if wk != 0.0 {
                for q in up[k]..d {
                    w[ui[q]] -= ux[q] * wk;
                }
            }
        }
        x[..m].copy_from_slice(&w[..m]);
    }

    /// x := A_kk⁻ᵀ x
    pub(super) fn solve_transposed(&self, x: &mut [f64], w: &mut [f64], unrefined: bool) {
        let lu = match self.lu() {
            BlockLu::Multifrontal(c) => {
                return self.multifrontal_solve(c, x, 1, true, unrefined);
            }
            BlockLu::Sparse(lu) => lu,
        };
        let m = self.pattern.m;
        let (lp, li, lx, up, ui, ux, pinv) =
            (&lu.lp[..], &lu.li[..], &lu.lx[..], &lu.up[..], &lu.ui[..], &lu.ux[..], &lu.pinv[..]);
        w[..m].copy_from_slice(&x[..m]);
        for k in 0..m {
            let d = up[k + 1] - 1;
            let mut s = w[k];
            for q in up[k]..d {
                s -= ux[q] * w[ui[q]];
            }
            w[k] = s / ux[d];
        }
        for k in (0..m).rev() {
            let mut s = w[k];
            for q in lp[k] + 1..lp[k + 1] {
                s -= lx[q] * w[li[q]];
            }
            w[k] = s;
        }
        for i in 0..m {
            x[i] = w[pinv[i]];
        }
    }
}

impl BlockFactors {
    /// Factorizes the values in `values`: multifrontal when the analysis has that part for the
    /// block and no pivot is zero, else by Gilbert–Peierls.
    pub(super) fn factor(&mut self, pattern: &BlockPattern, settings: FactorSettings) {
        let core = pattern.multifrontal.as_ref().zip(settings.core_precision);
        let Some((symbolic, precision)) = core else {
            return self.factor_sparse(pattern, settings.pivot_tolerance);
        };
        // The old factors stay until the new ones exist (the f64 factors that mixed precision
        // made on demand go first). Freed first, they would lower the peak of a
        // refactorization, but an allocator that returns freed memory to the system
        // (glibc without `platform::tune_allocator`) makes the new factors fault it in
        // again, which makes the refactorization slower.
        if let Factors::Multifrontal(old) = &mut self.factors
            && let Multifrontal::Mixed(old) = &mut **old
        {
            old.double = Default::default();
        }
        match Multifrontal::new(pattern, symbolic, &self.values, precision, settings) {
            Some(factors) => {
                self.factors = Factors::Multifrontal(Box::new(factors));
                self.singular = false;
            }
            // static structure failed (zero pivot), and with it the diagonal assumption:
            // threshold partial pivoting for this block and these values
            None => self.factor_sparse(pattern, settings.pivot_tolerance.max(0.1)),
        }
    }

    fn factor_sparse(&mut self, pattern: &BlockPattern, pivot_tolerance: f64) {
        // (into the arrays of the factorization before; multifrontal factors go)
        let mut lu = match std::mem::take(&mut self.factors) {
            Factors::Sparse(lu) => lu,
            Factors::Multifrontal(_) => SparseLu::default(),
        };
        self.singular = !lu.factor(pattern, &self.values, pivot_tolerance);
        self.factors = Factors::Sparse(lu);
    }
}

impl Multifrontal {
    /// None: a zero pivot.
    fn new(
        pattern: &BlockPattern,
        symbolic: &MultifrontalSymbolic,
        values: &[f64],
        precision: Precision,
        settings: FactorSettings,
    ) -> Option<Multifrontal> {
        let pivot_needed = AtomicBool::new(false);
        let context = settings.context(&pivot_needed, settings.threads);
        match precision {
            Precision::F64 => {
                factor_parallel::<f64>(symbolic, values, context).map(Multifrontal::F64)
            }
            Precision::F32 => {
                factor_parallel::<f32>(symbolic, values, context).map(Multifrontal::F32)
            }
            Precision::Mixed => match factor_parallel::<f32>(symbolic, values, context) {
                Some(single) => Some(Multifrontal::Mixed(MixedFactors {
                    single,
                    double: Default::default(),
                    stalled: Default::default(),
                    spent: Default::default(),
                    pivot_needed,
                    max_abs: if pattern.is_dense() {
                        max_abs(values, settings.threads)
                    } else {
                        0.0
                    },
                })),
                // values outside the f32 range (a matrix in units of 1e-60), or a zero pivot:
                // f64 factors tell
                None => factor_parallel::<f64>(symbolic, values, context).map(Multifrontal::F64),
            },
        }
    }
}

/// The largest |value|.
fn max_abs(values: &[f64], threads: &Threads) -> f64 {
    let top = |v: &[f64]| v.iter().fold(0f64, |a, x| a.max(x.abs()));
    let pool = if values.len() >= PARALLEL_MATVEC_NNZ { threads.pool() } else { None };
    match pool {
        Some(pool) => {
            // (a maximum: the same result whatever the split)
            use rayon::prelude::*;
            let chunk = values.len().div_ceil(threads.count());
            pool.install(|| values.par_chunks(chunk).map(top).reduce(|| 0.0, f64::max))
        }
        None => top(values),
    }
}

impl SparseLu {
    /// Gilbert–Peierls left-looking LU with diagonal-preferring threshold pivoting (the
    /// algorithm of CSparse cs_lu with the identity column order, since the block is already
    /// AMD-ordered symmetrically). False when a column has no usable pivot.
    fn factor(&mut self, pattern: &BlockPattern, values: &[f64], pivot_tolerance: f64) -> bool {
        let mut has_pivots = true;
        let m = pattern.m;
        // the block's column pointers, rows and values: short names in the style of CSparse
        // (its Ap, Ai, Ax), beside lp, li, lx and up, ui, ux of the factors
        let (bp, bi, bx) = (&pattern.colptr, &pattern.rowidx, values);
        let d0: Vec<f64> = (0..m)
            .map(|j| (bp[j]..bp[j + 1]).find(|&p| bi[p] == j).map_or(0.0, |p| bx[p].abs()))
            .collect();
        let estimated_nnz = 4 * bi.len() + m;
        self.lp.clear();
        self.li.clear();
        self.lx.clear();
        self.up.clear();
        self.ui.clear();
        self.ux.clear();
        self.li.reserve(estimated_nnz);
        self.lx.reserve(estimated_nnz);
        self.ui.reserve(estimated_nnz);
        self.ux.reserve(estimated_nnz);
        self.pinv.clear();
        self.pinv.resize(m, NONE);
        let mut x = vec![0f64; m];
        let mut xi = vec![0usize; m];
        let mut stack = vec![0usize; m];
        let mut pstack = vec![0usize; m];
        let mut mark = vec![false; m];
        for k in 0..m {
            self.lp.push(self.li.len());
            self.up.push(self.ui.len());
            // --- reach: DFS from the pattern of B(:,k) through the columns of L
            let mut top = m;
            for p in bp[k]..bp[k + 1] {
                let j0 = bi[p];
                if mark[j0] {
                    continue;
                }
                let mut head = 0usize;
                stack[0] = j0;
                while head != NONE {
                    let j = stack[head];
                    let jn = self.pinv[j];
                    if !mark[j] {
                        mark[j] = true;
                        pstack[head] = if jn == NONE { 0 } else { self.lp[jn] };
                    }
                    let end = if jn == NONE { 0 } else { self.lp[jn + 1] };
                    let mut done = true;
                    let mut q = pstack[head];
                    while q < end {
                        let i = self.li[q];
                        q += 1;
                        if !mark[i] {
                            pstack[head] = q;
                            head += 1;
                            stack[head] = i;
                            done = false;
                            break;
                        }
                    }
                    if done {
                        top -= 1;
                        xi[top] = j;
                        head = head.wrapping_sub(1);
                    }
                }
            }
            for &i in &xi[top..m] {
                mark[i] = false;
            }
            // --- numeric sparse triangular solve x = L \ B(:,k)
            for p in bp[k]..bp[k + 1] {
                x[bi[p]] = bx[p];
            }
            for &j in &xi[top..m] {
                let jn = self.pinv[j];
                if jn == NONE {
                    continue;
                }
                let xj = x[j];
                for q in self.lp[jn] + 1..self.lp[jn + 1] {
                    x[self.li[q]] -= self.lx[q] * xj;
                }
            }
            // --- pivot: prefer the diagonal when it is large enough
            let mut ipiv = NONE;
            let mut max_abs = -1.0f64;
            for &i in &xi[top..m] {
                if self.pinv[i] == NONE {
                    let t = x[i].abs();
                    if t > max_abs {
                        max_abs = t;
                        ipiv = i;
                    }
                } else {
                    self.ui.push(self.pinv[i]);
                    self.ux.push(x[i]);
                }
            }
            if ipiv == NONE || !(max_abs > 0.0) || !max_abs.is_finite() {
                // structurally or numerically singular (or non-finite) block: no panic, the
                // factors get a NaN pivot and the solver reports the matrix as singular
                has_pivots = false;
                if ipiv == NONE {
                    ipiv = (0..m).find(|&i| self.pinv[i] == NONE).unwrap_or(k);
                }
                x[ipiv] = f64::NAN;
            }
            // the diagonal, unless it is small against the column maximum and against the
            // entry the matrix had there (the second ratio does not depend on units)
            if self.pinv[k] == NONE
                && x[k] != 0.0
                && (x[k].abs() >= max_abs * pivot_tolerance
                    || (pivot_tolerance < 1e-6
                        && x[k].abs() >= d0[k] * pivot_tolerance
                        && d0[k] > 0.0))
            {
                ipiv = k;
            }
            let piv = x[ipiv];
            self.ui.push(k);
            self.ux.push(piv);
            self.pinv[ipiv] = k;
            self.li.push(ipiv);
            self.lx.push(1.0);
            let inv = 1.0 / piv;
            for &i in &xi[top..m] {
                if self.pinv[i] == NONE {
                    self.li.push(i);
                    self.lx.push(x[i] * inv);
                }
                x[i] = 0.0;
            }
        }
        self.lp.push(self.li.len());
        self.up.push(self.ui.len());
        for i in self.li.iter_mut() {
            *i = self.pinv[*i];
        }
        has_pivots
    }
}
