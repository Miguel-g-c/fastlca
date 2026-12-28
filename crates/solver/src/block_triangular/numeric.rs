//! The factorization of the whole matrix (`BtfLu`): the factors of every block, and solves
//! by substitution through the blocks, for one right-hand side or many.

use super::{
    Block, BlockFactors, BlockLu, BtfLu, BtfSymbolic, FactorSettings, Factors, Multifrontal,
    NON_FINITE, NONE, PARALLEL_MATVEC_NNZ, Precision,
};
use crate::profile::{Stage, Timer};
use crate::threads::Threads;
use crate::tuning::Tuning;
use std::sync::Arc;

/// y (n×k row-major) = b (n×k column-major), in cache-sized tiles.
fn transpose_tiled(b: &[f64], n: usize, k: usize, y: &mut [f64]) {
    const TILE: usize = 32;
    for i0 in (0..n).step_by(TILE) {
        let i1 = (i0 + TILE).min(n);
        for c0 in (0..k).step_by(TILE) {
            let c1 = (c0 + TILE).min(k);
            for c in c0..c1 {
                for i in i0..i1 {
                    y[i * k + c] = b[c * n + i];
                }
            }
        }
    }
}

/// b (n×k column-major) = y (n×k row-major).
fn untranspose_tiled(y: &[f64], n: usize, k: usize, b: &mut [f64]) {
    const TILE: usize = 32;
    for i0 in (0..n).step_by(TILE) {
        let i1 = (i0 + TILE).min(n);
        for c0 in (0..k).step_by(TILE) {
            let c1 = (c0 + TILE).min(k);
            for c in c0..c1 {
                for i in i0..i1 {
                    b[c * n + i] = y[i * k + c];
                }
            }
        }
    }
}

impl BtfLu {
    /// The factorization of `vals`, the values of a matrix with the pattern `sym` is the
    /// analysis of, in the order of that matrix (see `factor_values`). `pivot_tolerance`: the pivot
    /// threshold of Gilbert–Peierls. `core_precision`: the precision of the multifrontal
    /// factors of the large blocks (None: Gilbert–Peierls on every block, also when the
    /// analysis has the multifrontal part). Whether the factors can be used: `singular_reason`.
    ///
    /// `threads` threads, in a pool of this factorization's own when there are several.
    #[cfg(feature = "internals")]
    pub fn new(
        sym: Arc<BtfSymbolic>,
        pivot_tolerance: f64,
        core_precision: Option<Precision>,
        threads: usize,
        tuning: Tuning,
        vals: &[f64],
    ) -> BtfLu {
        BtfLu::with_threads(
            sym,
            pivot_tolerance,
            core_precision,
            Threads::new(threads),
            tuning,
            vals,
        )
    }

    /// `new` on the threads of its owner.
    pub(crate) fn with_threads(
        sym: Arc<BtfSymbolic>,
        pivot_tolerance: f64,
        core_precision: Option<Precision>,
        threads: Threads,
        tuning: Tuning,
        vals: &[f64],
    ) -> BtfLu {
        let blocks = sym.blocks.iter().map(|_| BlockFactors::default()).collect();
        let mut lu = BtfLu {
            pivot_tolerance,
            core_precision,
            threads,
            tuning,
            sym,
            blocks,
            diagonal: Vec::new(),
            off_values: Vec::new(),
        };
        lu.factor_values(vals);
        lu
    }

    /// From now on the factorization uses `threads` (it was made on others of the same
    /// count, see `Threads::on_own_threads`).
    pub(crate) fn set_threads(&mut self, threads: Threads) {
        debug_assert!(threads.count() == self.threads.count());
        self.threads = threads;
    }

    /// The experiment settings this factorization was made with.
    pub(crate) fn tuning(&self) -> Tuning {
        self.tuning
    }

    /// The precision of the multifrontal blocks (none: Gilbert–Peierls alone).
    pub(crate) fn core_precision(&self) -> Option<Precision> {
        self.core_precision
    }

    /// True when single-precision factors are in use (mixed precision).
    pub fn is_mixed(&self) -> bool {
        self.core_precision == Some(Precision::Mixed)
    }

    /// Why the last factorization cannot be used, if so.
    pub fn singular_reason(&self) -> Option<&'static str> {
        let sym = &*self.sym;
        for b in 0..sym.starts.len() - 1 {
            let s = sym.starts[b];
            if sym.block_of[b] == NONE {
                let d = self.diagonal[s];
                if d == 0.0 {
                    return Some(
                        "singular matrix: a product with no (or a zero) diagonal entry outside any cycle",
                    );
                }
                if !d.is_finite() {
                    return Some(NON_FINITE);
                }
            } else if self.blocks[sym.block_of[b]].singular {
                return Some(
                    "singular matrix: a cycle of products has no usable pivot (or a non-finite entry)",
                );
            }
        }
        None
    }

    /// Block `i` of the analysis with its numbers.
    #[inline(always)]
    fn block<'a>(&'a self, sym: &'a BtfSymbolic, i: usize) -> Block<'a> {
        Block { pattern: &sym.blocks[i], factors: &self.blocks[i], settings: self.settings(sym) }
    }

    #[inline(always)]
    fn settings<'a>(&'a self, sym: &'a BtfSymbolic) -> FactorSettings<'a> {
        FactorSettings {
            pivot_tolerance: self.pivot_tolerance,
            core_precision: self.core_precision,
            tuning: self.tuning,
            threads: &self.threads,
            backups: &sym.backups,
        }
    }

    fn solve_one(&self, sym: &BtfSymbolic, x: &mut [f64], w: &mut [f64], unrefined: bool) {
        // x is in new ordering; block upper triangular back substitution
        for b in (0..sym.starts.len() - 1).rev() {
            let (s, e) = (sym.starts[b], sym.starts[b + 1]);
            // a product the demand does not reach stays exactly zero (also when its
            // own block is singular: 0/0 must not turn into NaN)
            if x[s..e].iter().all(|&v| v == 0.0) {
                continue;
            }
            if sym.block_of[b] == NONE {
                x[s] /= self.diagonal[s];
            } else {
                self.block(sym, sym.block_of[b]).solve(&mut x[s..e], w, unrefined);
            }
            for c in s..e {
                let xc = x[c];
                if xc != 0.0 {
                    for q in sym.off_colptr[c]..sym.off_colptr[c + 1] {
                        x[sym.off_rowidx[q]] -= self.off_values[q] * xc;
                    }
                }
            }
        }
    }

    fn solve_one_transposed(
        &self,
        sym: &BtfSymbolic,
        x: &mut [f64],
        w: &mut [f64],
        unrefined: bool,
    ) {
        for b in 0..sym.starts.len() - 1 {
            let (s, e) = (sym.starts[b], sym.starts[b + 1]);
            for c in s..e {
                let mut v = x[c];
                for q in sym.off_colptr[c]..sym.off_colptr[c + 1] {
                    v -= self.off_values[q] * x[sym.off_rowidx[q]];
                }
                x[c] = v;
            }
            if x[s..e].iter().all(|&v| v == 0.0) {
                continue;
            }
            if sym.block_of[b] == NONE {
                x[s] /= self.diagonal[s];
            } else {
                self.block(sym, sym.block_of[b]).solve_transposed(&mut x[s..e], w, unrefined);
            }
        }
    }
}

impl BtfLu {
    /// The order of unit right-hand sides in which consecutive columns of A⁻¹ share most
    /// of their structure: BTF position order; inside a multifrontal block, its
    /// elimination (postorder) order, so a batch of columns spans few subtrees.
    #[cfg(feature = "internals")]
    pub fn column_order(&self) -> Vec<usize> {
        let sym = &*self.sym;
        let mut out = Vec::with_capacity(sym.n);
        for b in 0..sym.starts.len() - 1 {
            let (s, e) = (sym.starts[b], sym.starts[b + 1]);
            let block_index = sym.block_of[b];
            match (block_index != NONE).then(|| self.block(sym, block_index).lu()) {
                Some(BlockLu::Multifrontal(c)) => {
                    out.extend(c.symbolic.order().iter().map(|&l| sym.perm[s + l]))
                }
                _ => out.extend(sym.perm[s..e].iter().copied()),
            }
        }
        out
    }

    /// Non-zeros in the factors (L + U, with the diagonal and the entries between blocks).
    pub fn lu_nnz(&self) -> usize {
        let sym = &*self.sym;
        let singles = sym.block_of.iter().filter(|&&b| b == NONE).count();
        singles
            + sym.off_rowidx.len()
            + (0..sym.blocks.len())
                .map(|i| match self.block(sym, i).lu() {
                    BlockLu::Multifrontal(c) => c.symbolic.factor_entries,
                    // (nothing before the first factorization)
                    BlockLu::Sparse(lu) => {
                        (lu.li.len() + lu.ui.len()).saturating_sub(sym.blocks[i].m)
                    }
                })
                .sum::<usize>()
    }

    /// Whether a block with f32 factors that were not enough for a solve has no f64 factors
    /// either (`MixedFactors::double`): `solve_columns` can then leave columns without an answer.
    pub(crate) fn has_block_refused_in_f64(&self) -> bool {
        self.blocks.iter().any(|b| match &b.factors {
            Factors::Multifrontal(factors) => match &**factors {
                Multifrontal::Mixed(mixed) => matches!(mixed.double.get(), Some(None)),
                Multifrontal::F64(_) | Multifrontal::F32(_) => false,
            },
            Factors::Sparse(_) => false,
        })
    }

    /// Whether `vals` (in the order of the analyzed matrix) are the values this
    /// factorization holds, to the bit except for the sign of a zero.
    pub(crate) fn holds_values(&self, vals: &[f64]) -> bool {
        let sym = &*self.sym;
        vals.len() == sym.nnz
            && sym
                .diagonal_source
                .iter()
                .zip(&self.diagonal)
                .all(|(&p, &d)| p == NONE || vals[p] == d)
            && sym.off_source.iter().zip(&self.off_values).all(|(&p, &v)| vals[p] == v)
            && sym.blocks.iter().zip(&self.blocks).all(|(pattern, factors)| {
                pattern.value_source.iter().zip(&factors.values).all(|(&p, &v)| vals[p] == v)
            })
    }

    /// Factorizes the values of a matrix with the analyzed pattern, in the order of that
    /// matrix. The caller has compared the pattern.
    ///
    /// # Panics
    ///
    /// When `vals` does not hold one value per entry of the analyzed matrix.
    pub fn factor_values(&mut self, vals: &[f64]) {
        let sym = self.sym.clone();
        assert!(
            vals.len() == sym.nnz,
            "factor: {} values for a pattern of {} entries",
            vals.len(),
            sym.nnz
        );
        // the values go into the buffers of the factorization before (clear keeps them)
        self.diagonal.clear();
        self.diagonal
            .extend(sym.diagonal_source.iter().map(|&p| if p == NONE { 0.0 } else { vals[p] }));
        self.off_values.clear();
        self.off_values.extend(sym.off_source.iter().map(|&p| vals[p]));
        // (the fields themselves, not `settings()`: the blocks next to them are written)
        let settings = FactorSettings {
            pivot_tolerance: self.pivot_tolerance,
            core_precision: self.core_precision,
            tuning: self.tuning,
            threads: &self.threads,
            backups: &sym.backups,
        };
        for (factors, pattern) in self.blocks.iter_mut().zip(&sym.blocks) {
            factors.values.clear();
            let pool = if pattern.value_source.len() >= PARALLEL_MATVEC_NNZ {
                self.threads.pool()
            } else {
                None
            };
            match pool {
                Some(pool) => {
                    use rayon::prelude::*;
                    let (values, value_source) = (&mut factors.values, &pattern.value_source);
                    pool.install(|| {
                        values.par_extend(
                            value_source.par_iter().with_min_len(1 << 16).map(|&p| vals[p]),
                        )
                    });
                }
                None => factors.values.extend(pattern.value_source.iter().map(|&p| vals[p])),
            }
            factors.factor(pattern, settings);
        }
    }

    /// k right-hand sides (column-major, n × k at the start of `b`) through the factors.
    /// The caller has checked the sizes, and that the factors can be used (`singular_reason`).
    /// `unrefined`: in mixed precision, one pass through the f32 factors without refinement.
    /// What that returns shows the quality of the factorization itself, which refinement
    /// would hide.
    pub fn solve_columns(&self, b: &mut [f64], k: usize, transpose: bool, unrefined: bool) {
        let sym = &*self.sym;
        let n = sym.n;
        assert!(b.len() >= n * k, "solve: {} values for {k} right-hand sides of {n}", b.len());
        // many right-hand sides and several threads: split the columns
        let threads = self.threads.count();
        let pool = if k >= 256 * threads { self.threads.pool() } else { None };
        if let Some(pool) = pool {
            use rayon::prelude::*;
            let chunk = k.div_ceil(threads);
            pool.install(|| {
                b[..n * k].par_chunks_mut(n * chunk).for_each(|part| {
                    let columns = part.len() / n;
                    self.solve_sequential(sym, part, columns, transpose, unrefined);
                })
            });
            return;
        }
        if k == 1 {
            // one right-hand side: plain vectors, no layout changes
            let mut x: Vec<f64> = sym.perm.iter().map(|&v| b[v]).collect();
            let mut w = vec![0f64; sym.max_block];
            if transpose {
                self.solve_one_transposed(sym, &mut x, &mut w, unrefined)
            } else {
                self.solve_one(sym, &mut x, &mut w, unrefined)
            }
            for (i, &v) in sym.perm.iter().enumerate() {
                b[v] = x[i];
            }
            return;
        }
        self.solve_sequential(sym, b, k, transpose, unrefined);
    }

    fn solve_sequential(
        &self,
        sym: &BtfSymbolic,
        b: &mut [f64],
        k: usize,
        transpose: bool,
        unrefined: bool,
    ) {
        let t_all = Timer::start();
        let n = sym.n;
        // Interleaved (row-major) working layout: the k values of one row are
        // contiguous, so off-diagonal-block updates and 1×1 blocks are vector ops.
        // column-major b -> row-major (tiled transpose), then whole-row permutation
        let mut x = vec![0f64; n * k];
        let mut y = vec![0f64; n * k];
        transpose_tiled(b, n, k, &mut y);
        for (i, &v) in sym.perm.iter().enumerate() {
            x[i * k..(i + 1) * k].copy_from_slice(&y[v * k..(v + 1) * k]);
        }
        let mut w = vec![0f64; sym.max_block];
        let mut buf = vec![0f64; sym.max_block * k];
        let n_blocks = sym.starts.len() - 1;
        let solve_block = |block_index: usize, x: &mut [f64], buf: &mut [f64], w: &mut [f64]| {
            let (s, e) = (sym.starts[block_index], sym.starts[block_index + 1]);
            if sym.block_of[block_index] == NONE {
                let d = 1.0 / self.diagonal[s];
                for v in &mut x[s * k..(s + 1) * k] {
                    *v *= d;
                }
                return;
            }
            let block = self.block(sym, sym.block_of[block_index]);
            // batches of more than 4: the row-major kernels of the multifrontal factors.
            // (Up to 4 the column kernels of `multifrontal::solve` are faster, one column at a time.)
            if k > 4
                && let BlockLu::Multifrontal(c) = block.lu()
            {
                let t0 = Timer::start();
                block.multifrontal_solve_row_major(c, &mut x[s * k..e * k], k, transpose);
                if e - s >= 1000 {
                    t0.add(Stage::SolveBigBlocks);
                }
            } else {
                let m = e - s;
                // to column-major m × k for the block solver
                for i in 0..m {
                    for c in 0..k {
                        buf[c * m + i] = x[(s + i) * k + c];
                    }
                }
                let t0 = Timer::start();
                block.solve_multi(&mut buf[..m * k], k, transpose, w, unrefined);
                if m >= 1000 {
                    t0.add(Stage::SolveBigBlocks);
                }
                for i in 0..m {
                    for c in 0..k {
                        x[(s + i) * k + c] = buf[c * m + i];
                    }
                }
            }
        };
        // RHS sparsity: a unit demand only reaches its upstream supply chain, so most
        // blocks of a column of A⁻¹ are zero; skip them entirely.
        let all_zero = |x: &[f64], s: usize, e: usize| x[s * k..e * k].iter().all(|&v| v == 0.0);
        if !transpose {
            for block_index in (0..n_blocks).rev() {
                let (s, e) = (sym.starts[block_index], sym.starts[block_index + 1]);
                if all_zero(&x, s, e) {
                    continue;
                }
                solve_block(block_index, &mut x, &mut buf, &mut w);
                for col in s..e {
                    let (lo, hi) = x.split_at_mut(col * k);
                    let xc = &hi[..k];
                    for q in sym.off_colptr[col]..sym.off_colptr[col + 1] {
                        let (r, v) = (sym.off_rowidx[q], self.off_values[q]);
                        // r < s <= col: the target row lies in `lo`
                        for (t, &xv) in lo[r * k..r * k + k].iter_mut().zip(xc) {
                            *t -= v * xv;
                        }
                    }
                }
            }
        } else {
            for block_index in 0..n_blocks {
                let (s, e) = (sym.starts[block_index], sym.starts[block_index + 1]);
                for col in s..e {
                    let (lo, hi) = x.split_at_mut(col * k);
                    let xc = &mut hi[..k];
                    for q in sym.off_colptr[col]..sym.off_colptr[col + 1] {
                        let (r, v) = (sym.off_rowidx[q], self.off_values[q]);
                        for (t, &xv) in xc.iter_mut().zip(&lo[r * k..r * k + k]) {
                            *t -= v * xv;
                        }
                    }
                }
                if !all_zero(&x, s, e) {
                    solve_block(block_index, &mut x, &mut buf, &mut w);
                }
            }
        }
        for (i, &v) in sym.perm.iter().enumerate() {
            y[v * k..(v + 1) * k].copy_from_slice(&x[i * k..(i + 1) * k]);
        }
        untranspose_tiled(&y, n, k, b);
        t_all.add(Stage::SolveBatch);
    }

    /// A line about the analysis for reports: blocks, fronts, flops.
    pub fn info(&self) -> String {
        let sym = &*self.sym;
        // (a block has multifrontal factors only with a precision for them)
        let precision = self.core_precision.unwrap_or(Precision::F64);
        let core: Vec<String> = (0..sym.blocks.len())
            .filter_map(|i| match self.block(sym, i).lu() {
                BlockLu::Multifrontal(c) => Some(c),
                BlockLu::Sparse(_) => None,
            })
            .map(|c| {
                let top: Vec<String> = c
                    .symbolic
                    .heaviest(3)
                    .iter()
                    .map(|(k, r, g)| format!("{k}x{r}:{g:.1}"))
                    .collect();
                format!(
                    "mf(n={} snodes={} max_front={} gflop={:.2} {:?} top=[{}] {}{})",
                    c.symbolic.size(),
                    c.symbolic.n_supernodes,
                    c.symbolic.max_front,
                    c.symbolic.flops / 1e9,
                    precision,
                    top.join(" "),
                    c.symbolic.extend_add_stats(),
                    if c.symbolic.dense { " dense_front" } else { "" }
                )
            })
            .collect();
        format!(
            "btf_blocks={} max_block={} tol={} {}",
            sym.starts.len() - 1,
            sym.max_block,
            self.pivot_tolerance,
            core.join(" ")
        )
    }
}
