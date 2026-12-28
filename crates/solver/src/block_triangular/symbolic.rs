//! The analysis: the strongly connected blocks of the matrix in the order that makes it
//! block triangular, the pattern and the fill-reducing order of every block, and which
//! blocks take the multifrontal path or count as dense.

use super::{BlockPattern, BtfSymbolic, NONE};
use crate::matrix::CscRef;
use crate::profile::{self, Timer};
use crate::threads::Threads;

/// Strongly connected components of the graph j -> i (a_ij != 0), returned in
/// Tarjan completion order. For an edge j -> i across components, i's component
/// completes first, so this order makes P A Pᵀ block *upper* triangular.
pub(crate) fn scc_blocks(a: CscRef) -> Vec<Vec<usize>> {
    let n = a.n;
    let mut index = vec![NONE; n];
    let mut low = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut stack = Vec::new();
    let mut call: Vec<(usize, usize)> = Vec::new();
    let mut counter = 0;
    let mut blocks = Vec::new();
    for s in 0..n {
        if index[s] != NONE {
            continue;
        }
        index[s] = counter;
        low[s] = counter;
        counter += 1;
        stack.push(s);
        on_stack[s] = true;
        call.push((s, a.colptr[s]));
        while let Some(&mut (v, ref mut p)) = call.last_mut() {
            if *p < a.colptr[v + 1] {
                let w = a.rowidx[*p];
                *p += 1;
                if index[w] == NONE {
                    index[w] = counter;
                    low[w] = counter;
                    counter += 1;
                    stack.push(w);
                    on_stack[w] = true;
                    call.push((w, a.colptr[w]));
                } else if on_stack[w] {
                    low[v] = low[v].min(index[w]);
                }
            } else {
                call.pop();
                if let Some(&(u, _)) = call.last() {
                    low[u] = low[u].min(low[v]);
                }
                if low[v] == index[v] {
                    let mut component = Vec::new();
                    loop {
                        let w = stack.pop().unwrap();
                        on_stack[w] = false;
                        component.push(w);
                        if w == v {
                            break;
                        }
                    }
                    blocks.push(component);
                }
            }
        }
    }
    blocks
}

/// Whether the keys of `permuted_sorted` can hold n rows and nnz entries: a row and a
/// position in 32 bits each.
fn fits_keys(n: usize, nnz: usize) -> Result<(), String> {
    if n <= u32::MAX as usize && nnz < u32::MAX as usize {
        Ok(())
    } else {
        Err(format!(
            "matrix too large: {n} rows and {nnz} entries, the analysis indexes fewer than 2^32 of each"
        ))
    }
}

/// The pattern of P A Pᵀ (new index = `pos[old]`) with sorted columns: the column pointers,
/// and one key for each entry, its new row in the high half and its position in `a.values`
/// in the low half (so entries of one row, if a column had several, are in the order of
/// `a.values`). A large matrix with several threads: each column filled and sorted on
/// them. Otherwise two counting passes, no comparisons: the entries bucketed by new row
/// in increasing new column, then back into their columns in increasing new row. Both give
/// the same keys.
fn permuted_sorted(a: CscRef, pos: &[usize], threads: &Threads) -> (Vec<usize>, Vec<u64>) {
    use rayon::prelude::*;
    let n = a.n;
    let mut inverse = vec![0usize; n];
    for (v, &c) in pos.iter().enumerate() {
        inverse[c] = v;
    }
    let mut colptr = vec![0usize; n + 1];
    for c in 0..n {
        let v = inverse[c];
        colptr[c + 1] = colptr[c] + (a.colptr[v + 1] - a.colptr[v]);
    }
    let mut keys = vec![0u64; colptr[n]];
    let pool = if colptr[n] > 1 << 20 { threads.pool() } else { None };
    let Some(pool) = pool else {
        // rows: where each new row starts in the buckets
        let mut row_start = vec![0usize; n + 1];
        for &r in &a.rowidx[..colptr[n]] {
            row_start[pos[r] + 1] += 1;
        }
        for i in 0..n {
            row_start[i + 1] += row_start[i];
        }
        // by row, in increasing new column: (column, position in a.values)
        let mut by_row = vec![0u64; colptr[n]];
        let mut next = row_start.clone();
        for (c, &v) in inverse.iter().enumerate() {
            for p in a.colptr[v]..a.colptr[v + 1] {
                let i = pos[a.rowidx[p]];
                by_row[next[i]] = ((c as u64) << 32) | p as u64;
                next[i] += 1;
            }
        }
        drop(next);
        // back into the columns, in increasing new row
        let mut next = colptr[..n].to_vec();
        for i in 0..n {
            for &e in &by_row[row_start[i]..row_start[i + 1]] {
                let c = (e >> 32) as usize;
                keys[next[c]] = ((i as u64) << 32) | (e & 0xffff_ffff);
                next[c] += 1;
            }
        }
        return (colptr, keys);
    };
    // split the key array into per-column slices
    let mut slices: Vec<&mut [u64]> = Vec::with_capacity(n);
    let mut rest = &mut keys[..];
    for c in 0..n {
        let (head, tail) = rest.split_at_mut(colptr[c + 1] - colptr[c]);
        slices.push(head);
        rest = tail;
    }
    let fill = |(c, col): (usize, &mut &mut [u64])| {
        let v = inverse[c];
        for (k, p) in (a.colptr[v]..a.colptr[v + 1]).enumerate() {
            col[k] = ((pos[a.rowidx[p]] as u64) << 32) | p as u64;
        }
        col.sort_unstable();
    };
    pool.install(|| slices.par_iter_mut().enumerate().with_min_len(64).for_each(fill));
    (colptr, keys)
}

/// The pattern of one diagonal block with sorted columns, in local indices (the position
/// of each row in `component`): what the ordering works on. `component_order[v]` is `block_start` plus the
/// position of `v` in `component`, for the rows of this block.
fn block_pattern(
    a: CscRef,
    component: &[usize],
    component_order: &[usize],
    block_start: usize,
) -> (Vec<usize>, Vec<usize>) {
    let m = component.len();
    let mut colptr = Vec::with_capacity(m + 1);
    colptr.push(0);
    let mut rowidx =
        Vec::with_capacity(component.iter().map(|&v| a.colptr[v + 1] - a.colptr[v]).sum());
    for &v in component {
        let start = rowidx.len();
        // a row of another block is before block_start (and wraps) or past the block
        rowidx.extend(
            a.rowidx[a.colptr[v]..a.colptr[v + 1]]
                .iter()
                .map(|&r| component_order[r].wrapping_sub(block_start))
                .filter(|&k| k < m),
        );
        rowidx[start..].sort_unstable();
        colptr.push(rowidx.len());
    }
    (colptr, rowidx)
}

/// A block that takes the multifrontal path (`MULTIFRONTAL_MIN_BLOCK` rows or more) may be
/// treated as one dense front (see `dense_block`) when its non-zeros fill at least this
/// fraction of it (above 1 = never)
const DENSE_MIN_FILL: f64 = 0.25;
/// ... when at most this share of its vertices is sparse enough for AMD to order
const DENSE_SPARSE_SHARE: f64 = 0.05;
/// ... and when its factors are proven to fill completely within this many columns.
const DENSE_PROOF_COLUMNS: usize = 64;
/// (completely: all but this share of the later rows, the zeros a relaxed supernode takes)
const DENSE_PROOF_FILL: f64 = 0.98;

/// Whether a strongly connected block is so dense that the fill-reducing ordering, the
/// elimination tree and the column structures (most of the symbolic time on a dense
/// input-output table) can be skipped and the block factored as one dense front in the
/// order it comes in.
///
/// Three conditions, counted in one pass over the block's entries (split over `threads`):
/// * the block is at least `DENSE_MIN_FILL` full (a cheap gate: sparse blocks leave at once);
/// * AMD would have nothing to order: it sets aside every vertex with more than
///   max(16, √m) neighbors and leaves those in their natural order, so if all but
///   `DENSE_SPARSE_SHARE` of the vertices are of that kind, the natural order is what
///   the ordering would return;
/// * in that order the factors fill completely: the column structures of L (of the
///   pattern of B + Bᵀ) are computed for the first `DENSE_PROOF_COLUMNS` columns, and one
///   of them, j, must hold every later row. Its parent is then j + 1 with a full
///   structure too, and so on: from j on, the factors are one dense block, which is
///   what a symbolic factorization would find. The columns before j join the front
///   (at most `DENSE_PROOF_COLUMNS` of them). For a block of fewer than
///   2 · `DENSE_PROOF_COLUMNS` rows the proof says little (at 64 rows it always holds,
///   with j the last column): such a block is taken on its fill and its share of sparse
///   vertices, and its dense front costs at most about 2/3 · 128³ ≈ 1.4 Mflop.
///
/// Any block of the multifrontal path may qualify: the dense front is a multifrontal one,
/// and the conditions above do not depend on a minimum size. A smaller block is factored
/// by Gilbert–Peierls in the order AMD gives it, so it is never a dense front.
///
/// `local[v]` = 1 + index of v in `component`, 0 outside (scratch, restored on return).
fn dense_block(a: CscRef, component: &[usize], local: &mut [u32], threads: &Threads) -> bool {
    use rayon::prelude::*;
    let m = component.len();
    if m < MULTIFRONTAL_MIN_BLOCK || m * m > u32::MAX as usize {
        return false;
    }
    let min_entries = DENSE_MIN_FILL * (m * m) as f64;
    let upper: usize = component.iter().map(|&v| a.colptr[v + 1] - a.colptr[v]).sum();
    if (upper as f64) < min_entries {
        return false;
    }
    for (k, &v) in component.iter().enumerate() {
        local[v] = k as u32 + 1;
    }
    // per column: entries inside the block; per row: the same; and the adjacency
    // (bitsets over the block) of the first `proof_columns` vertices, columns and rows together
    let proof_columns = DENSE_PROOF_COLUMNS.min(m);
    let words = m.div_ceil(64);
    let (column_counts, row_counts, mut adjacency) = {
        let local = &*local;
        // the counts of `vertices`, which start at position `c0` of the block
        let count = |c0: usize, vertices: &[usize]| {
            let mut rows = vec![0u32; m];
            let mut cols = Vec::with_capacity(vertices.len());
            let mut adjacency = vec![0u64; proof_columns * words];
            for (c, &v) in (c0..).zip(vertices) {
                let mut cnt = 0u32;
                for &i in &a.rowidx[a.colptr[v]..a.colptr[v + 1]] {
                    let l = local[i] as usize;
                    if l != 0 {
                        let r = l - 1;
                        rows[r] += 1;
                        cnt += 1;
                        if r < proof_columns {
                            adjacency[r * words + c / 64] |= 1 << (c % 64);
                        }
                        if c < proof_columns {
                            adjacency[c * words + r / 64] |= 1 << (r % 64);
                        }
                    }
                }
                cols.push(cnt);
            }
            (cols, rows, adjacency)
        };
        let parts: Vec<(Vec<u32>, Vec<u32>, Vec<u64>)> = match threads.pool() {
            Some(pool) => {
                let chunk = m.div_ceil(4 * threads.count()).max(64);
                pool.install(|| {
                    component
                        .par_chunks(chunk)
                        .enumerate()
                        .map(|(t, vertices)| count(t * chunk, vertices))
                        .collect()
                })
            }
            None => vec![count(0, component)],
        };
        let mut column_counts = Vec::with_capacity(m);
        let mut row_counts = vec![0u32; m];
        let mut adjacency = vec![0u64; proof_columns * words];
        for (c, r, b) in parts {
            column_counts.extend(c);
            row_counts.iter_mut().zip(&r).for_each(|(x, y)| *x += y);
            adjacency.iter_mut().zip(&b).for_each(|(x, y)| *x |= y);
        }
        (column_counts, row_counts, adjacency)
    };
    for &v in component {
        local[v] = 0;
    }
    let nnz: usize = column_counts.iter().map(|&c| c as usize).sum();
    // (a vertex has at least max(row, column) − 1 neighbors)
    let amd_dense = (m as f64).sqrt().max(16.0);
    let sparse =
        (0..m).filter(|&k| (column_counts[k].max(row_counts[k]) as f64 - 1.0) <= amd_dense).count();
    // column structures of L for the first columns: struct(j) = (adjacency(j) ∪ struct of
    // the children of j) ∩ {rows after j}; the parent of a column is its first row
    let mut full_from = None;
    let mut parent = vec![usize::MAX; proof_columns];
    for j in 0..proof_columns {
        let (done, rest) = adjacency.split_at_mut(j * words);
        let structure_j = &mut rest[..words];
        for c in 0..j {
            if parent[c] == j {
                structure_j
                    .iter_mut()
                    .zip(&done[c * words..(c + 1) * words])
                    .for_each(|(x, y)| *x |= y);
            }
        }
        // keep the rows after j
        for w in structure_j.iter_mut().take(j / 64) {
            *w = 0;
        }
        structure_j[j / 64] &= if j % 64 == 63 { 0 } else { !0u64 << (j % 64 + 1) };
        let cnt: usize = structure_j.iter().map(|w| w.count_ones() as usize).sum();
        if (cnt as f64) >= DENSE_PROOF_FILL * (m - 1 - j) as f64 {
            full_from = Some(j);
            break;
        }
        parent[j] = structure_j
            .iter()
            .position(|&w| w != 0)
            .map(|w| w * 64 + structure_j[w].trailing_zeros() as usize)
            .unwrap_or(usize::MAX);
    }
    let dense = nnz as f64 >= min_entries
        && sparse as f64 <= DENSE_SPARSE_SHARE * m as f64
        && full_from.is_some();
    profile::note(|| {
        format!(
            "dense_block: m={m} fill={:.3} sparse vertices={sparse} full from column {full_from:?} -> {dense}",
            nnz as f64 / (m * m) as f64
        )
    });
    dense
}

/// Blocks at least this large use the multifrontal path.
pub const MULTIFRONTAL_MIN_BLOCK: usize = 64;

impl BtfSymbolic {
    /// Analyzes a matrix that `Csc::new` accepts. `multifrontal`: large blocks get
    /// the analysis of the multifrontal factorization, and near-dense ones become one
    /// dense front. An error for a matrix beyond the sizes the analysis can index. The
    /// work on a large matrix is split over `threads`.
    pub(crate) fn new(
        a: CscRef,
        multifrontal: bool,
        threads: &Threads,
    ) -> Result<BtfSymbolic, String> {
        let n = a.n;
        fits_keys(n, a.nnz())?;
        // (clocks and laps: with the feature `profile` only)
        let t_an = Timer::start();
        let components = scc_blocks(a);
        let t_scc = t_an.ms();
        let mut t_pat = 0.0;
        let mut t_amd = 0.0;
        let mut t_mf = 0.0;
        // AMD inside each non-trivial block, on the block's own pattern. `component_order` numbers
        // the rows component by component: where each row is in its block.
        let mut component_order = vec![0usize; n];
        let mut component_start = Vec::with_capacity(components.len());
        {
            let mut k = 0;
            for component in &components {
                component_start.push(k);
                for &v in component {
                    component_order[v] = k;
                    k += 1;
                }
            }
        }
        // near-dense blocks keep their own order and become one dense front
        let dense_component: Vec<bool> = if multifrontal {
            let mut local = vec![0u32; n];
            components.iter().map(|c| dense_block(a, c, &mut local, threads)).collect()
        } else {
            vec![false; components.len()]
        };
        let t_dense = t_an.ms();
        let mut perm = Vec::with_capacity(n);
        let mut starts = vec![0];
        for (component_index, component) in components.iter().enumerate() {
            if component.len() == 1 {
                perm.push(component[0]);
            } else if dense_component[component_index] {
                perm.extend_from_slice(component);
            } else {
                let t0 = Timer::start();
                let (colptr, rowidx) =
                    block_pattern(a, component, &component_order, component_start[component_index]);
                let pattern_ms = t0.ms();
                let ordering = crate::order::fill_reducing(component.len(), &colptr, &rowidx)?;
                t_pat += pattern_ms;
                t_amd += t0.ms() - pattern_ms;
                for &k in &ordering {
                    perm.push(component[k]);
                }
            }
            starts.push(perm.len());
        }
        let mut pos = vec![0usize; n]; // orig -> new
        for (k, &v) in perm.iter().enumerate() {
            pos[v] = k;
        }
        let n_blocks = starts.len() - 1;
        // split entries into diagonal blocks and off-diagonal (upper) part
        let mut blocks = Vec::new();
        let mut block_of = vec![NONE; n_blocks];
        let mut diagonal_source = vec![NONE; n];
        let mut off_colptr = vec![0usize; n + 1];
        let mut off_rowidx = Vec::new();
        let mut off_source = Vec::new();
        let mut max_block = 1;
        // P A Pᵀ with sorted columns
        let t_pre2 = t_an.ms();
        let (permuted_colptr, permuted_keys) = permuted_sorted(a, &pos, threads);
        let t_ps2 = t_an.ms();
        for b in 0..n_blocks {
            let (s, e) = (starts[b], starts[b + 1]);
            let m = e - s;
            let mut block = BlockPattern {
                m,
                colptr: vec![0],
                rowidx: Vec::new(),
                value_source: Vec::new(),
                multifrontal: None,
            };
            if m > 1 {
                // (an upper bound: the block's columns hold a few entries of other blocks)
                block.rowidx.reserve_exact(permuted_colptr[e] - permuted_colptr[s]);
                block.value_source.reserve_exact(permuted_colptr[e] - permuted_colptr[s]);
                block.colptr.reserve_exact(m);
            }
            for c in s..e {
                for &key in &permuted_keys[permuted_colptr[c]..permuted_colptr[c + 1]] {
                    let (r, p) = ((key >> 32) as usize, (key as u32) as usize);
                    if r >= s {
                        assert!(r < e, "not block upper triangular");
                        if m == 1 {
                            diagonal_source[c] = p;
                        } else {
                            block.rowidx.push(r - s);
                            block.value_source.push(p);
                        }
                    } else {
                        off_rowidx.push(r);
                        off_source.push(p);
                    }
                }
                off_colptr[c + 1] = off_rowidx.len();
                if m > 1 {
                    block.colptr.push(block.rowidx.len());
                }
            }
            if m > 1 {
                if multifrontal && m >= MULTIFRONTAL_MIN_BLOCK {
                    let t0 = Timer::start();
                    let sym = if dense_component[b] {
                        crate::multifrontal::analyze_dense(m, &block.colptr, &block.rowidx, threads)
                    } else {
                        crate::multifrontal::analyze(m, &block.colptr, &block.rowidx)?
                    };
                    t_mf += t0.ms();
                    block.multifrontal = Some(sym);
                }
                max_block = max_block.max(m);
                block_of[b] = blocks.len();
                blocks.push(block);
            }
        }
        profile::note(|| {
            format!(
                "analyze (ms): scc={t_scc:.2} dense@{t_dense:.2} patterns={t_pat:.2} amd={t_amd:.2} pre2@{t_pre2:.2} perm2@{t_ps2:.2} mf_symbolic={t_mf:.2} total={:.2}",
                t_an.ms()
            )
        });
        Ok(BtfSymbolic {
            n,
            nnz: a.nnz(),
            perm,
            starts,
            blocks,
            block_of,
            diagonal_source,
            off_colptr,
            off_rowidx,
            off_source,
            max_block,
            backups: Default::default(),
        })
    }

    /// `new` for a whole matrix, on the calling thread.
    #[cfg(feature = "internals")]
    pub fn analyze(a: &crate::Csc, multifrontal: bool) -> Result<BtfSymbolic, String> {
        BtfSymbolic::new(a.view(), multifrontal, &Threads::one())
    }

    /// For an analysis made of a matrix M whose entry p is entry `src[p]` of another
    /// matrix A (M is A with its rows in another order): the factorizations then take the
    /// values in the order of A.
    pub(crate) fn remap_sources(&mut self, src: &[usize]) {
        let map = |p: &mut usize| {
            if *p != NONE {
                *p = src[*p];
            }
        };
        self.diagonal_source.iter_mut().for_each(map);
        self.off_source.iter_mut().for_each(map);
        self.blocks.iter_mut().for_each(|b| b.value_source.iter_mut().for_each(map));
    }

    /// From now on the factorizations of this analysis take their backup buffers from
    /// those of `of`, and leave them there: for the analysis of a rescue, which is made
    /// for one factorization of `of`'s matrix and never refactorized. With buffers of its
    /// own, every refactorization that needs a rescue would map and fault in new ones,
    /// and keep them for nothing.
    pub(crate) fn share_backups(&mut self, of: &BtfSymbolic) {
        self.backups = of.backups.clone();
    }

    /// Size of the largest strongly connected block.
    pub(crate) fn largest_block(&self) -> usize {
        self.max_block
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two counting passes give the keys of a sort of each column, also for a column
    /// with two entries in one row (they keep the order of `a.values`), and so does the
    /// parallel path for a matrix above its size.
    #[test]
    fn permuted_sorted_gives_the_keys_of_a_sort() {
        let sorted = |a: CscRef, pos: &[usize]| {
            let n = a.n;
            let mut inv = vec![0usize; n];
            pos.iter().enumerate().for_each(|(v, &c)| inv[c] = v);
            let mut keys = Vec::new();
            for &v in &inv {
                let start = keys.len();
                keys.extend(
                    (a.colptr[v]..a.colptr[v + 1])
                        .map(|p| ((pos[a.rowidx[p]] as u64) << 32) | p as u64),
                );
                keys[start..].sort_unstable();
            }
            keys
        };
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for (n, per) in [(1usize, 1usize), (7, 3), (500, 9), (1200, 900)] {
            let mut colptr = vec![0usize];
            let mut rowidx = Vec::new();
            for _ in 0..n {
                rowidx.extend((0..per).map(|_| (rnd() % n as u64) as usize));
                colptr.push(rowidx.len());
            }
            let vals = vec![1f64; rowidx.len()];
            let a = CscRef { n, colptr: &colptr, rowidx: &rowidx, values: &vals };
            let mut pos: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                pos.swap(i, (rnd() % (i as u64 + 1)) as usize);
            }
            let want = sorted(a, &pos);
            for threads in [1, 4] {
                let (cp, keys) = permuted_sorted(a, &pos, &Threads::new(threads));
                assert_eq!(cp.last(), Some(&rowidx.len()));
                assert!(keys == want, "n={n} {threads} threads");
            }
        }
    }

    /// The keys of the analysis hold a row and a position in 32 bits each: beyond that a
    /// matrix is refused with an error, not an assertion.
    #[test]
    fn a_matrix_beyond_32_bit_keys_is_an_error() {
        let max = u32::MAX as usize;
        assert!(fits_keys(max, max - 1).is_ok());
        for (n, nnz) in [(max + 1, 10), (10, max), (1 << 40, 1 << 40)] {
            assert!(fits_keys(n, nnz).is_err_and(|why| why.contains("too large")), "{n} {nnz}");
        }
    }
}
