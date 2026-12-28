//! The factorization: every front is assembled and its pivot block eliminated, subtrees in
//! parallel, then the top of the tree.

use super::blas::Real;
use super::front_lu::{NO_PIVOTING_TINY, recursive_lu, recursive_lu_no_pivoting, small_front_lu};
use super::{
    BackupBuffers, FactorContext, KeptBuffer, MultifrontalFactors, MultifrontalSymbolic, NONE,
};
use crate::profile::{self, Stage, Timer};
use crate::threads::Threads;
use std::os::raw::c_int;

struct FactoredFront<T> {
    ok: bool,
    l_panel: Vec<T>,
    u_panel: Vec<T>,
    ipiv: Vec<c_int>,
    update: Vec<T>,
}

/// A front with at least this many pivots goes through our blocked LU (`recursive_lu_no_pivoting`,
/// `recursive_lu`), whatever `Tuning::small_front_flops` says.
const BLOCKED_LU_PIVOTS: usize = 768;

/// Copy of a big front's pivot columns, kept while elimination without pivoting is
/// tried on the front itself. The buffer comes from those the analysis keeps
/// (`BackupBuffers`): a fresh allocation of this size is mapped and faulted in page by page
/// every time, which can take a tenth of a factorization on Linux.
struct FrontBackup<'a, T: Real> {
    buffer: Vec<T>,
    len: usize,
    huge: bool,
    /// where the buffer goes back to
    backups: &'a BackupBuffers,
}

/// Buffers above this size (bytes) are not kept between factorizations ...
const KEPT_BUFFER_MAX_BYTES: usize = 256 << 20;
/// ... and an analysis keeps at most this many per float type.
const KEPT_BUFFERS_PER_TYPE: usize = 2;

impl<'a, T: Real> FrontBackup<'a, T> {
    /// A copy of `src`, made on `threads`, in a buffer of `backups` if one fits; `huge`: a
    /// new buffer asks for huge pages.
    fn of(src: &[T], threads: &Threads, huge: bool, backups: &'a BackupBuffers) -> Self {
        let mut buffer = {
            let mut kept = T::kept_buffers(backups).lock().unwrap();
            match kept.iter().position(|k| k.huge == huge && k.buffer.len() >= src.len()) {
                Some(i) => kept.swap_remove(i).buffer,
                None => Vec::new(),
            }
        };
        if buffer.len() < src.len() {
            // zeros, which the allocator gets as untouched pages from the system
            buffer = vec![T::default(); src.len()];
            if huge {
                crate::platform::advise_huge(&mut buffer);
            }
        }
        let dst = &mut buffer[..src.len()];
        let pool = if src.len() >= 1 << 20 { threads.pool() } else { None };
        match pool {
            Some(pool) => {
                use rayon::prelude::*;
                let chunk = src.len().div_ceil(threads.count());
                pool.install(|| {
                    dst.par_chunks_mut(chunk)
                        .zip(src.par_chunks(chunk))
                        .for_each(|(d, s)| d.copy_from_slice(s))
                });
            }
            None => dst.copy_from_slice(src),
        }
        FrontBackup { buffer, len: src.len(), huge, backups }
    }

    fn values(&self) -> &[T] {
        &self.buffer[..self.len]
    }
}

impl<T: Real> Drop for FrontBackup<'_, T> {
    fn drop(&mut self) {
        if std::mem::size_of_val(&self.buffer[..]) <= KEPT_BUFFER_MAX_BYTES {
            let mut kept = T::kept_buffers(self.backups).lock().unwrap();
            if kept.len() < KEPT_BUFFERS_PER_TYPE {
                kept.push(KeptBuffer { buffer: std::mem::take(&mut self.buffer), huge: self.huge });
            }
        }
    }
}

/// A dense block with at least this many entries is assembled on several threads.
const PARALLEL_ASSEMBLY_ENTRIES: usize = 1 << 21;

/// Assembles and partially factorizes the front of supernode `s`.
fn factor_node<T: Real>(
    sym: &MultifrontalSymbolic,
    s: usize,
    values: &[f64],
    updates: &[(usize, Vec<T>)],
    context: FactorContext,
) -> FactoredFront<T> {
    crate::simd::run(
        #[inline(always)]
        || factor_node_impl(sym, s, values, updates, context),
    )
}

#[inline(always)]
fn factor_node_impl<T: Real>(
    sym: &MultifrontalSymbolic,
    s: usize,
    values: &[f64],
    updates: &[(usize, Vec<T>)],
    context: FactorContext,
) -> FactoredFront<T> {
    let t_asm = Timer::start();
    let supernode = &sym.supernodes[s];
    let r = supernode.rows.len();
    let k = supernode.last - supernode.first;
    let mut f = vec![T::default(); r * r];
    if context.tuning.huge_pages {
        crate::platform::advise_huge(&mut f);
    }
    let t_alloc = t_asm.ms();
    // |a_jj| of the pivots as the matrix has them: the scale-free reference of the pivot test
    let mut d0 = vec![0f64; k];
    let threads = context.threads.count();
    let pool = if sym.dense && supernode.assembly.len() >= PARALLEL_ASSEMBLY_ENTRIES {
        context.threads.pool()
    } else {
        None
    };
    if let Some(pool) = pool {
        // one dense front holding the whole block (tens of millions of entries, listed
        // column by column): stripes of columns on the factorization's threads
        use rayon::prelude::*;
        let cols = r.div_ceil(4 * threads).max(1);
        pool.install(|| {
            f.par_chunks_mut(cols * r).zip(d0.par_chunks_mut(cols)).enumerate().for_each(
                |(t, (fs, ds))| {
                    let c0 = t * cols;
                    let lo = supernode.assembly.partition_point(|&(p, _)| (p as usize) < c0 * r);
                    let hi = supernode
                        .assembly
                        .partition_point(|&(p, _)| (p as usize) < (c0 + cols) * r);
                    for &(p, src) in &supernode.assembly[lo..hi] {
                        let q = p as usize - c0 * r;
                        fs[q] += T::from_f64(values[src as usize]);
                        let (col, row) = (q / r, q % r);
                        if col + c0 == row {
                            ds[col] += values[src as usize];
                        }
                    }
                },
            )
        });
    } else {
        for &(p, src) in &supernode.assembly {
            f[p as usize] += T::from_f64(values[src as usize]);
            let (col, row) = (p as usize / r, p as usize % r);
            if col == row && col < k {
                d0[col] += values[src as usize];
            }
        }
    }
    d0.iter_mut().for_each(|v| *v = v.abs());
    let pool = if r >= 1024 && updates.len() > 1 { context.threads.pool() } else { None };
    if let Some(pool) = pool {
        // big front: extend-add in parallel over stripes of destination columns, each
        // stripe takes the child columns that land in it
        use rayon::prelude::*;
        let stripes = 4 * threads;
        let width = r.div_ceil(stripes);
        let mut cols: Vec<&mut [T]> = f.chunks_mut(width * r).collect();
        pool.install(|| {
            cols.par_iter_mut().enumerate().for_each(|(stripe, dst)| {
                let (c0, c1) = (stripe * width, ((stripe + 1) * width).min(r));
                for (c, upd) in updates {
                    let relative_map = &sym.supernodes[*c].relative_map;
                    let rc = relative_map.len();
                    for jj in 0..rc {
                        let tc = relative_map[jj] as usize;
                        if tc < c0 || tc >= c1 {
                            continue;
                        }
                        let pj = (tc - c0) * r;
                        let col = &upd[jj * rc..(jj + 1) * rc];
                        let d = &mut dst[pj..pj + r];
                        for (&t, &v) in relative_map.iter().zip(col) {
                            d[t as usize] += v;
                        }
                    }
                }
            })
        });
    } else {
        for (c, upd) in updates {
            let relative_map = &sym.supernodes[*c].relative_map;
            let runs = &sym.supernodes[*c].relative_runs;
            let rc = relative_map.len();
            if runs.len() * 4 > rc {
                // short runs: plain scatter through the relative map
                for jj in 0..rc {
                    let pj = relative_map[jj] as usize * r;
                    let col = &upd[jj * rc..(jj + 1) * rc];
                    let dst = &mut f[pj..pj + r];
                    for (&t, &v) in relative_map.iter().zip(col) {
                        dst[t as usize] += v;
                    }
                }
                continue;
            }
            for jj in 0..rc {
                let pj = relative_map[jj] as usize * r;
                let col = &upd[jj * rc..(jj + 1) * rc];
                for &(src, tgt, len) in runs {
                    let (src, tgt, len) = (src as usize, tgt as usize, len as usize);
                    let dst = &mut f[pj + tgt..pj + tgt + len];
                    for (d, &v) in dst.iter_mut().zip(&col[src..src + len]) {
                        *d += v;
                    }
                }
            }
        }
    }
    t_asm.add(Stage::Assemble);
    if r >= 1500 {
        profile::note(|| {
            format!(
                "  big front r={r} k={k}: assemble {:.2} ms (alloc {t_alloc:.2} ms, {} children)",
                t_asm.ms(),
                updates.len()
            )
        });
    }
    let t_lu = Timer::start();
    let mut ipiv = vec![0 as c_int; k];
    // big fronts: our blocked right-looking LU (large GEMM updates) beats LAPACK's
    // getrf on the matrix units. `in_place`: the elimination left U12 and the
    // Schur complement in the front, with its row swaps applied (only `small_front_lu`
    // does); the others factorize the pivot block alone
    let pivot_needed = context.pivot_needed;
    let (info, in_place) = if k >= BLOCKED_LU_PIVOTS
        && context.tuning.try_without_pivoting
        && !pivot_needed.load(std::sync::atomic::Ordering::Relaxed)
    {
        // static pivots first (see recursive_lu_no_pivoting); partial pivoting from a copy if refused
        // the leading 64×64 block decides most refusals: try it on a copy first
        let b = 64.min(k);
        let mut lead = vec![T::default(); b * b];
        for j in 0..b {
            lead[j * b..(j + 1) * b].copy_from_slice(&f[j * r..j * r + b]);
        }
        let tp = Timer::start();
        let keep = if recursive_lu_no_pivoting(b, &mut lead, b, 64, NO_PIVOTING_TINY, &d0[..b]) {
            Some(FrontBackup::of(
                &f[..k * r],
                context.threads,
                context.tuning.huge_pages,
                context.backups,
            ))
        } else {
            None
        };
        profile::note(|| {
            format!("  precheck {:.3} ms keep={}", tp.ms(), keep.as_ref().map_or(0, |b| b.len))
        });
        if keep.is_some() && recursive_lu_no_pivoting(k, &mut f, r, 64, NO_PIVOTING_TINY, &d0) {
            for (t, p) in ipiv.iter_mut().enumerate() {
                *p = t as c_int + 1;
            }
            (0, false)
        } else {
            pivot_needed.store(true, std::sync::atomic::Ordering::Relaxed);
            if let Some(keep) = &keep {
                f[..k * r].copy_from_slice(keep.values());
            }
            (recursive_lu(k, k, &mut f, r, &mut ipiv, 128), false)
        }
    } else if k >= BLOCKED_LU_PIVOTS {
        (recursive_lu(k, k, &mut f, r, &mut ipiv, 128), false)
    } else if (k as u64) * (r as u64) * (r as u64) <= context.tuning.small_front_flops {
        // small fronts (most fronts of an LCA matrix): one hand-written elimination of the
        // whole front instead of four LAPACK/BLAS calls whose overhead exceeds the work
        (small_front_lu(k, r, &mut f, &mut ipiv, &d0), true)
    } else if context.tuning.try_without_pivoting
        && !pivot_needed.load(std::sync::atomic::Ordering::Relaxed)
    {
        let keep = f[..k * r].to_vec();
        if recursive_lu_no_pivoting(k, &mut f, r, 64, NO_PIVOTING_TINY, &d0) {
            for (t, p) in ipiv.iter_mut().enumerate() {
                *p = t as c_int + 1;
            }
            (0, false)
        } else {
            f[..k * r].copy_from_slice(&keep);
            (T::getrf(k, &mut f, r, &mut ipiv), false)
        }
    } else {
        (T::getrf(k, &mut f, r, &mut ipiv), false)
    };
    // a zero pivot inside the supernode block: report failure, the caller falls back
    // to the threshold-pivoting sparse LU for this block
    let ok = info == 0;
    let rk = r - k;
    for t in 0..if in_place { 0 } else { k } {
        let p = ipiv[t] as usize - 1;
        if p != t {
            for j in k..r {
                f.swap(j * r + t, j * r + p);
            }
        }
    }
    let (mut u_panel, mut update) = (Vec::new(), Vec::new());
    if rk > 0 && in_place {
        // U12 and the Schur complement are in the front: copy them out
        update = vec![T::default(); rk * rk];
        u_panel = vec![T::default(); k * rk];
        for j in 0..rk {
            let col = &f[(k + j) * r..(k + j + 1) * r];
            u_panel[j * k..(j + 1) * k].copy_from_slice(&col[..k]);
            update[j * rk..(j + 1) * rk].copy_from_slice(&col[k..]);
        }
    } else if rk > 0 {
        let (left, right) = f.split_at_mut(k * r);
        // U12 = L11⁻¹ F12
        T::trsm(true, false, false, true, k, rk, left, r, right, r);
        // L21 = F21 U11⁻¹  (U11 copied out to avoid aliasing the panel)
        let mut u11 = vec![T::default(); k * k];
        for j in 0..k {
            u11[j * k..(j + 1) * k].copy_from_slice(&left[j * r..j * r + k]);
        }
        T::trsm(false, true, false, false, rk, k, &u11, k, &mut left[k..], r);
        // S = F22 - L21 U12   (the bulk of the flops: one GEMM)
        let (l21, f12) = (&left[k..], &right[..]);
        update = vec![T::default(); rk * rk];
        for j in 0..rk {
            update[j * rk..(j + 1) * rk].copy_from_slice(&f12[j * r + k..j * r + r]);
        }
        T::gemm(false, false, rk, rk, k, -1.0, l21, r, f12, r, 1.0, &mut update, rk);
        u_panel = vec![T::default(); k * rk];
        for j in 0..rk {
            u_panel[j * k..(j + 1) * k].copy_from_slice(&f12[j * r..j * r + k]);
        }
    }
    // the front is kept as the L panel: its k pivot columns, at their size. glibc splits a
    // heap block in place and shrinks a mapped one with mremap; mimalloc keeps a block
    // that stays above half its size and copies a smaller one; macOS shrinks in place,
    // and copies when the new size falls in a smaller size class.
    f.truncate(k * r);
    f.shrink_to_fit();
    t_lu.add(Stage::Eliminate);
    if r >= 1500 {
        profile::note(|| format!("  big front r={r} k={k}: lu {:.2} ms", t_lu.ms()));
    }
    FactoredFront { ok, l_panel: f, u_panel, ipiv, update }
}

/// Factorizes the supernodes `nodes` (a union of complete subtrees, in postorder),
/// pulling children updates from `pending` and leaving roots' updates there.
fn factor_range<T: Real>(
    sym: &MultifrontalSymbolic,
    values: &[f64],
    nodes: &[usize],
    pending: &mut Vec<(usize, Vec<T>)>,
    context: FactorContext,
) -> Vec<(usize, FactoredFront<T>)> {
    let mut out = Vec::with_capacity(nodes.len());
    for &s in nodes {
        let kids = &sym.supernodes[s].children;
        let mut ups = Vec::with_capacity(kids.len());
        pending.retain_mut(|(c, u)| {
            if sym.supernodes[*c].parent == s {
                ups.push((*c, std::mem::take(u)));
                false
            } else {
                true
            }
        });
        let mut node = factor_node(sym, s, values, &ups, context);
        drop(ups);
        pending.push((s, std::mem::take(&mut node.update)));
        out.push((s, node));
    }
    out
}

/// A front with at least this many flops is worth the BLAS's own threads.
const BLAS_PARALLEL_FLOPS: f64 = 2e8;

/// What an entry of a front costs in memory traffic (assembly, update matrix), in flops,
/// when the work of a subtree is estimated to share the tree between threads.
const TRAFFIC_FLOPS_PER_ENTRY: f64 = 40.0;

/// Tree-parallel multifrontal factorization: independent subtrees run on
/// `context.threads` rayon workers, the top of the tree runs afterwards (where the big
/// fronts get Accelerate's own multithreading).
/// Returns None if a zero pivot was met (restricted pivoting failed).
pub fn factor_parallel<T: Real>(
    sym: &MultifrontalSymbolic,
    values: &[f64],
    context: FactorContext,
) -> Option<MultifrontalFactors<T>> {
    let t_fp = Timer::start();
    let threads = context.threads.count();
    let n_supernodes = sym.supernodes.len();
    let mut slots: Vec<Option<FactoredFront<T>>> = (0..n_supernodes).map(|_| None).collect();
    let mut pending: Vec<(usize, Vec<T>)> = Vec::new();
    // Even with one dominant front (the dense root of the cyclic core) the subtrees
    // below it are worth sharing: they can be half of the factorization time.
    // `Tuning::sequential_root` restores the sequential rule.
    let total_fl: f64 = sym.supernodes.iter().map(|s| s.flops).sum();
    let max_fl = sym.supernodes.iter().map(|s| s.flops).fold(0.0, f64::max);
    let pool = if max_fl > 0.75 * total_fl && context.tuning.sequential_root {
        None
    } else {
        context.threads.pool()
    };
    match pool {
        None => {
            // one thread (or `sequential_root`): the BLAS gets one too, whatever its
            // environment says, where the solver controls it (see blas_threads)
            let _blas = crate::blas_threads::hold_to_one_thread();
            let all: Vec<usize> = (0..n_supernodes).collect();
            for (s, node) in factor_range(sym, values, &all, &mut pending, context) {
                slots[s] = Some(node);
            }
        }
        Some(pool) => {
            use rayon::prelude::*;
            // subtree work (postorder: children before parents)
            // cost of a subtree: flops plus the memory traffic of its fronts (assembly,
            // update matrices), which dominates on chains of wide fronts with few pivots
            let mut work: Vec<f64> = sym
                .supernodes
                .iter()
                .map(|s| s.flops + TRAFFIC_FLOPS_PER_ENTRY * (s.rows.len() * s.rows.len()) as f64)
                .collect();
            for s in 0..n_supernodes {
                let p = sym.supernodes[s].parent;
                if p != NONE {
                    work[p] += work[s];
                }
            }
            // split the heaviest subtree until there are enough balanced tasks
            let mut tasks: Vec<usize> =
                (0..n_supernodes).filter(|&s| sym.supernodes[s].parent == NONE).collect();
            let mut top: Vec<usize> = Vec::new();
            loop {
                // balanced when the heaviest task is a small share of what is left to share
                let target = tasks.iter().map(|&t| work[t]).sum::<f64>() / (4.0 * threads as f64);
                let (idx, &heaviest) = match tasks
                    .iter()
                    .enumerate()
                    .max_by(|a, b| work[*a.1].partial_cmp(&work[*b.1]).unwrap())
                {
                    Some(x) => x,
                    None => break,
                };
                if (work[heaviest] <= target && tasks.len() >= threads)
                    || sym.supernodes[heaviest].children.is_empty()
                {
                    break;
                }
                tasks.swap_remove(idx);
                top.push(heaviest);
                tasks.extend_from_slice(&sym.supernodes[heaviest].children);
            }
            // a big front that cannot be split further (the single dense front of an IO
            // table, a dense leaf) is not subtree work: it goes with the top fronts, where
            // the BLAS gets all the threads instead of one
            let mut i = 0;
            while i < tasks.len() {
                let t = tasks[i];
                if sym.supernodes[t].children.is_empty()
                    && sym.supernodes[t].flops >= BLAS_PARALLEL_FLOPS
                {
                    tasks.swap_remove(i);
                    top.push(t);
                } else {
                    i += 1;
                }
            }
            // nodes of each task subtree: contiguous postorder range ending at its root
            let mut size = vec![1usize; n_supernodes];
            for s in 0..n_supernodes {
                let p = sym.supernodes[s].parent;
                if p != NONE {
                    size[p] += size[s];
                }
            }
            tasks.sort_by(|a, b| work[*b].partial_cmp(&work[*a]).unwrap());
            // of one subtree: its factored fronts, and the updates its root leaves for the parent
            type Subtree<T> = (Vec<(usize, FactoredFront<T>)>, Vec<(usize, Vec<T>)>);
            let results: Vec<Subtree<T>> = pool.install(|| {
                // one job per task: the tasks are sorted by weight, and rayon's default
                // splitting hands a thread whole runs of consecutive tasks, so the first
                // thread would get every heavy subtree and the others the leaves
                tasks
                    .par_iter()
                    .with_max_len(1)
                    .map(|&root| {
                        // the subtrees are the parallel work here: one BLAS thread each
                        let _blas = crate::blas_threads::hold_to_one_thread();
                        let nodes: Vec<usize> = (root + 1 - size[root]..=root).collect();
                        let mut pend = Vec::new();
                        let out = factor_range(sym, values, &nodes, &mut pend, context);
                        (out, pend)
                    })
                    .collect()
            });
            for (out, pend) in results {
                for (s, node) in out {
                    slots[s] = Some(node);
                }
                pending.extend(pend);
            }
            top.sort_unstable();
            profile::note(|| {
                format!(
                    "  factor_par: {} tasks in parallel done at {:.2} ms, {} top nodes",
                    tasks.len(),
                    t_fp.ms(),
                    top.len()
                )
            });
            // the fronts at the top one at a time: the big ones with a threaded BLAS, the
            // others (small calls, where BLAS threads only cost) with one thread
            for &t in &top {
                let supernode = &sym.supernodes[t];
                let big = supernode.flops >= BLAS_PARALLEL_FLOPS;
                let _blas = if big {
                    crate::blas_threads::allow_threads(threads)
                } else {
                    crate::blas_threads::hold_to_one_thread()
                };
                for (s, node) in factor_range(sym, values, &[t], &mut pending, context) {
                    slots[s] = Some(node);
                }
            }
        }
    }
    let mut l_panels = Vec::with_capacity(n_supernodes);
    let mut u_panels = Vec::with_capacity(n_supernodes);
    let mut ipiv = Vec::with_capacity(n_supernodes);
    for slot in slots {
        let n = slot.expect("supernode not factorized");
        if !n.ok {
            return None;
        }
        l_panels.push(n.l_panel);
        u_panels.push(n.u_panel);
        ipiv.push(n.ipiv);
    }
    let u_rows: Vec<Vec<T>> = u_panels
        .iter()
        .zip(&ipiv)
        .map(|(u, piv)| {
            let k = piv.len();
            let rk = u.len().checked_div(k).unwrap_or(0);
            if k == 0 || k > 64 || rk < 4 * k {
                return Vec::new();
            }
            let mut t = vec![T::default(); u.len()];
            for j in 0..rk {
                for i in 0..k {
                    t[i * rk + j] = u[j * k + i];
                }
            }
            t
        })
        .collect();
    Some(MultifrontalFactors { l_panels, u_panels, u_rows, ipiv })
}

#[cfg(test)]
mod tests {
    use super::{BackupBuffers, FrontBackup};
    use crate::threads::Threads;

    /// A buffer kept from a copy that asked for huge pages goes only to a copy that asks
    /// the same, and one kept without them only to a copy without them.
    #[test]
    fn a_kept_buffer_goes_to_a_copy_with_the_same_huge_pages_setting() {
        let backups = BackupBuffers::default();
        let one = Threads::one();
        let src = vec![1f64; 1000];
        let kept =
            |b: &BackupBuffers| b.f64.lock().unwrap().iter().map(|k| k.huge).collect::<Vec<bool>>();
        drop(FrontBackup::of(&src, &one, true, &backups));
        assert_eq!(kept(&backups), [true]);
        {
            // without huge pages: a new buffer, the huge one stays kept
            let _plain = FrontBackup::of(&src, &one, false, &backups);
            assert_eq!(kept(&backups), [true]);
            // with: the kept one is taken
            let _huge = FrontBackup::of(&src, &one, true, &backups);
            assert_eq!(kept(&backups), []);
        }
        // both go back, and each is taken by its own kind only
        assert_eq!(kept(&backups).len(), 2);
        let _plain = FrontBackup::of(&src, &one, false, &backups);
        assert_eq!(kept(&backups), [true]);
    }
}
