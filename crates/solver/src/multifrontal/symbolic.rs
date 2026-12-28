//! The analysis: from the pattern of a block in its elimination order to the supernodes,
//! their fronts and the tree the factorization follows.

use super::{MultifrontalSymbolic, NONE, Supernode};
use crate::profile::{self, Timer};
use crate::threads::Threads;

/// Symbolic analysis of a block that is treated as one dense front (see
/// `block_triangular::dense_block`): no ordering, no elimination tree, one supernode holding the
/// whole block in its own order. Only the assembly list is built, on `threads`.
pub fn analyze_dense(
    m: usize,
    colptr: &[usize],
    rowidx: &[usize],
    threads: &Threads,
) -> MultifrontalSymbolic {
    use rayon::prelude::*;
    assert!(m * m <= u32::MAX as usize && colptr[m] <= u32::MAX as usize, "dense block too large");
    let mut assembly = vec![(0u32, 0u32); colptr[m]];
    {
        let mut parts: Vec<(usize, &mut [(u32, u32)])> = Vec::with_capacity(m);
        let mut rest = &mut assembly[..];
        for c in 0..m {
            let (head, tail) = rest.split_at_mut(colptr[c + 1] - colptr[c]);
            parts.push((c, head));
            rest = tail;
        }
        let fill = |(c, out): (usize, &mut [(u32, u32)])| {
            for (o, p) in out.iter_mut().zip(colptr[c]..colptr[c + 1]) {
                *o = ((rowidx[p] + c * m) as u32, p as u32);
            }
        };
        match threads.pool() {
            Some(pool) => pool.install(|| parts.into_par_iter().with_min_len(64).for_each(fill)),
            None => parts.into_iter().for_each(fill),
        }
    }
    let mf = m as f64;
    let flops = 2.0 / 3.0 * mf * mf * mf + mf * mf;
    let supernodes = vec![Supernode {
        first: 0,
        last: m,
        rows: (0..m).collect(),
        children: vec![],
        parent: NONE,
        flops,
        relative_map: vec![],
        relative_runs: vec![],
        assembly,
    }];
    MultifrontalSymbolic {
        m,
        perm: (0..m).collect(),
        n_supernodes: 1,
        supernodes,
        max_front: m,
        factor_entries: m * m,
        flops,
        dense: true,
    }
}

/// A thin child is absorbed into its parent supernode, at the cost of explicit zeros in
/// the merged front, when its update matrix has more than this many entries ...
const ABSORB_BIG_UPDATE: usize = 1_000_000;
/// ... and the merged front is less than this share zeros.
const ABSORB_BIG_ZEROS: f64 = 0.5;

/// Whether 32 bits hold the position of every entry of a front of r rows, as the assembly
/// lists store it.
fn fits_positions(r: usize) -> Result<(), String> {
    if r <= 1 << 16 {
        Ok(())
    } else {
        Err(format!(
            "matrix too large: its factors have a dense front of {r} rows, the analysis indexes fronts of at most 2^16"
        ))
    }
}

/// `colptr`/`rowidx`: block pattern (CSC, block-local indices, sorted rows). An error for a
/// block with a front too large for `fits_positions`.
pub fn analyze(
    m: usize,
    colptr: &[usize],
    rowidx: &[usize],
) -> Result<MultifrontalSymbolic, String> {
    // (the laps are kept with the feature `profile` only)
    let t0 = Timer::start();
    let lap = |name: &str| profile::note(|| format!("  mf::analyze {name}: at {:.2} ms", t0.ms()));
    // (the elimination tree and the postorder below keep the names of CSparse's cs_etree
    // and cs_post: parent, post, head, next. The lower lists lp, li, the path-compression
    // array anc (cs_etree's ancestor) and the counts cnt (cs_counts' colcount) are short
    // names in the style of CSparse; Davis, Direct Methods for Sparse Linear Systems, 2006)
    // --- symmetric adjacency (lower neighbors per column) of B + Bᵀ
    // flat lists (CSR-like, counted first): on dense input-output tables per-column
    // vectors cost more than the elimination itself
    let (lp, li) = {
        let mut cnt = vec![0usize; m + 1];
        for j in 0..m {
            for &i in &rowidx[colptr[j]..colptr[j + 1]] {
                if i != j {
                    cnt[i.max(j) + 1] += 1;
                }
            }
        }
        for k in 0..m {
            cnt[k + 1] += cnt[k];
        }
        let lp = cnt.clone();
        let mut li = vec![0u32; lp[m]];
        for j in 0..m {
            for &i in &rowidx[colptr[j]..colptr[j + 1]] {
                if i != j {
                    let c = i.max(j);
                    li[cnt[c]] = i.min(j) as u32;
                    cnt[c] += 1;
                }
            }
        }
        (lp, li)
    };
    let lower = |k: usize| li[lp[k]..lp[k + 1]].iter().map(|&v| v as usize);
    lap("lower lists");
    // --- elimination tree (Liu, with path compression)
    let mut parent = vec![NONE; m];
    let mut anc = vec![NONE; m];
    for k in 0..m {
        for i0 in lower(k) {
            let mut i = i0;
            while i != NONE && i < k {
                let next = anc[i];
                anc[i] = k;
                if next == NONE {
                    parent[i] = k;
                }
                i = next;
            }
        }
    }
    lap("etree");
    // --- postorder
    let mut head = vec![NONE; m];
    let mut next = vec![NONE; m];
    for j in (0..m).rev() {
        if parent[j] != NONE {
            next[j] = head[parent[j]];
            head[parent[j]] = j;
        }
    }
    let mut post = Vec::with_capacity(m);
    let mut stack = Vec::new();
    for r in 0..m {
        if parent[r] != NONE {
            continue;
        }
        stack.push(r);
        while let Some(&v) = stack.last() {
            let c = head[v];
            if c == NONE {
                stack.pop();
                post.push(v);
            } else {
                head[v] = next[c];
                stack.push(c);
            }
        }
    }
    let mut perm = post; // new -> old
    let mut inv = vec![0usize; m];
    for (k, &o) in perm.iter().enumerate() {
        inv[o] = k;
    }
    let mut par: Vec<usize> = (0..m)
        .map(|k| {
            let p = parent[perm[k]];
            if p == NONE { NONE } else { inv[p] }
        })
        .collect();
    // The symmetric pattern in the new numbering, off the diagonal, twice: the rows below
    // the diagonal of each column (`below`) and the columns left of it in each row (`left`).
    let (below_p, below_i, left_p, left_i) = {
        let mut cb = vec![0usize; m + 1];
        let mut cl = vec![0usize; m + 1];
        for j in 0..m {
            for i in lower(j) {
                let (a, b) = (inv[i], inv[j]);
                cb[a.min(b) + 1] += 1;
                cl[a.max(b) + 1] += 1;
            }
        }
        for k in 0..m {
            cb[k + 1] += cb[k];
            cl[k + 1] += cl[k];
        }
        let (below_p, left_p) = (cb.clone(), cl.clone());
        let mut below_i = vec![0u32; below_p[m]];
        let mut left_i = vec![0u32; left_p[m]];
        for j in 0..m {
            for i in lower(j) {
                // pair (i < j) in old numbering -> column min(new), row max(new)
                let (a, b) = (inv[i], inv[j]);
                let (c, r) = if a < b { (a, b) } else { (b, a) };
                below_i[cb[c]] = r as u32;
                cb[c] += 1;
                left_i[cl[r]] = c as u32;
                cl[r] += 1;
            }
        }
        (below_p, below_i, left_p, left_i)
    };
    drop(li);
    let below = |c: usize| below_i[below_p[c]..below_p[c + 1]].iter().map(|&v| v as usize);
    let left = |r: usize| left_i[left_p[r]..left_p[r + 1]].iter().map(|&v| v as usize);
    lap("etree+postorder");
    // --- column counts of L: cnt[j] = rows below the diagonal in column j, without
    // building the columns (Gilbert, Ng and Peyton, "An efficient algorithm to compute row
    // and column counts for sparse Cholesky factorization", 1994, as CSparse's cs_counts
    // does it). The supernodes are decided on the counts alone; the rows of a front are
    // listed afterwards, once per front, which is far fewer rows than listing every
    // column.
    //
    // Row i of L holds the columns on the paths of the tree from each column linked to i
    // (in `left(i)`) up to i. A column j counts for the rows whose paths start in it
    // (j is a leaf of that row's subtree), and the count goes up the tree until the lowest
    // common ancestor with the previous leaf of the same row, where the two paths merge.
    // The numbering is a postorder, so the descendants of j are first[j]..j.
    let cnt: Vec<usize> = {
        let mut first = vec![NONE; m];
        let mut delta = vec![0isize; m];
        for k in 0..m {
            if first[k] == NONE {
                // a leaf of the tree: its own diagonal entry
                delta[k] = 1;
            }
            let mut j = k;
            while j != NONE && first[j] == NONE {
                first[j] = k;
                j = par[j];
            }
        }
        // the sets of the union-find hold the subtrees finished so far
        let mut ancestor: Vec<usize> = (0..m).collect();
        // per row i: 1 + the largest first[j] among its leaves so far (0: none), and the last leaf
        let mut maxfirst = vec![0usize; m];
        let mut prevleaf = vec![NONE; m];
        for j in 0..m {
            if par[j] != NONE {
                delta[par[j]] -= 1;
            }
            for i in below(j) {
                if first[j] < maxfirst[i] {
                    // a descendant of j is linked to i: j is not a leaf of row i
                    continue;
                }
                maxfirst[i] = first[j] + 1;
                let jprev = prevleaf[i];
                prevleaf[i] = j;
                delta[j] += 1;
                if jprev != NONE {
                    // q = lowest common ancestor of the previous leaf and j
                    let mut q = jprev;
                    while q != ancestor[q] {
                        q = ancestor[q];
                    }
                    let mut s = jprev;
                    while s != q {
                        let up = ancestor[s];
                        ancestor[s] = q;
                        s = up;
                    }
                    delta[q] -= 1;
                }
            }
            if par[j] != NONE {
                ancestor[j] = par[j];
            }
        }
        for j in 0..m {
            if par[j] != NONE {
                delta[par[j]] += delta[j];
            }
        }
        // delta[j] is now the count of column j with its diagonal
        delta.iter().map(|&d| (d - 1) as usize).collect()
    };
    lap("column counts");
    // --- fundamental supernodes
    let mut nchild = vec![0usize; m];
    for j in 0..m {
        if par[j] != NONE {
            nchild[par[j]] += 1;
        }
    }
    let mut fund: Vec<(usize, usize)> = Vec::new(); // [first, last)
    for j in 0..m {
        let joins = j > 0 && par[j - 1] == j && nchild[j] == 1 && cnt[j - 1] == cnt[j] + 1;
        if joins {
            fund.last_mut().unwrap().1 = j + 1;
        } else {
            fund.push((j, j + 1));
        }
    }
    // --- relaxed amalgamation of contiguous last children
    /// A supernode before its rows are listed: columns [first, last), `nrows` rows in its
    /// front (its columns, then the rows below the last one), `true_nnz` entries of L.
    #[derive(Clone, Copy)]
    struct SupernodeColumns {
        first: usize,
        last: usize,
        nrows: usize,
        true_nnz: usize,
    }
    let mut supernode_columns: Vec<SupernodeColumns> = Vec::new();
    for &(f, l) in &fund {
        let mut p = SupernodeColumns {
            first: f,
            last: l,
            nrows: (l - f) + cnt[l - 1],
            true_nnz: (f..l).map(|j| cnt[j] + 1).sum(),
        };
        while let Some(s) = supernode_columns.last() {
            let pc = par[s.last - 1];
            if s.last != p.first || pc == NONE || pc < p.first || pc >= p.last {
                break;
            }
            let c = (s.last - s.first) + (p.last - p.first);
            let r = (s.last - s.first) + p.nrows;
            let stored = c * r - c * (c - 1) / 2;
            let z = 1.0 - (s.true_nnz + p.true_nnz) as f64 / stored as f64;
            let ok = (c <= 4) || (c <= 16 && z < 0.8) || (c <= 48 && z < 0.1) || z < 0.05;
            if !ok {
                break;
            }
            let s = supernode_columns.pop().unwrap();
            p = SupernodeColumns {
                first: s.first,
                last: p.last,
                nrows: r,
                true_nnz: s.true_nnz + p.true_nnz,
            };
        }
        supernode_columns.push(p);
    }
    lap("supernodes");
    // --- absorb thin children into their parent supernode even when they are not
    // contiguous with it (hub-adjacent processes: few columns, huge row structure).
    // Their columns move right before the parent's (still a topological order of the
    // elimination tree, so the fill is unchanged); this removes their large update
    // matrices and extend-add traffic at the cost of a slightly larger dense front.
    let nsn0 = supernode_columns.len();
    let mut colsn0 = vec![0usize; m];
    for (s, t) in supernode_columns.iter().enumerate() {
        for j in t.first..t.last {
            colsn0[j] = s;
        }
    }
    // owner[s]: the parent that absorbed s, or s
    let mut owner: Vec<usize> = (0..nsn0).collect();
    {
        // columns, rows and entries of each supernode with what it has absorbed so far
        let mut tru: Vec<usize> = supernode_columns.iter().map(|t| t.true_nnz).collect();
        let mut kk: Vec<usize> = supernode_columns.iter().map(|t| t.last - t.first).collect();
        let mut nrows: Vec<usize> = supernode_columns.iter().map(|t| t.nrows).collect();
        for s in 0..nsn0 {
            let pc = par[supernode_columns[s].last - 1];
            if pc == NONE {
                continue;
            }
            // the parent is processed later (p > s), so it has not been absorbed yet
            let p = colsn0[pc];
            let c = kk[s] + kk[p];
            // rows of the merged node: p's rows and s's columns. The rows of s below its
            // columns are rows of p already: they are ancestors of s's last column, of
            // which the first is a column of p.
            let r = nrows[p] + kk[s];
            let stored = c * r - c * (c - 1) / 2;
            let z = 1.0 - (tru[s] + tru[p]) as f64 / stored as f64;
            let update = nrows[s] - kk[s];
            let big_update = update * update;
            let ok = z < 0.05
                || (c <= 16 && z < 0.8)
                || (big_update > ABSORB_BIG_UPDATE && z < ABSORB_BIG_ZEROS);
            if !ok {
                continue;
            }
            owner[s] = p;
            kk[p] += kk[s];
            tru[p] += tru[s];
            nrows[p] = r;
        }
    }
    // root[s]: the supernode that s ends in, through its owners
    let mut root: Vec<usize> = (0..nsn0).collect();
    for s in (0..nsn0).rev() {
        if owner[s] != s {
            root[s] = root[owner[s]];
        }
    }
    // --- rows of each front below its columns. Row i is below the last column of every
    // supernode on the path of the tree from a column linked to i up to i: walk each path
    // until it meets one walked already for this row. The rows come out in increasing order.
    let mut rows_below: Vec<Vec<usize>> = (0..nsn0)
        .map(|s| {
            Vec::with_capacity(if root[s] == s { cnt[supernode_columns[s].last - 1] } else { 0 })
        })
        .collect();
    let mut seen = vec![NONE; nsn0];
    for i in 0..m {
        for k in left(i) {
            let mut g = root[colsn0[k]];
            loop {
                let top = supernode_columns[g].last - 1;
                if top >= i || seen[g] == i {
                    break;
                }
                seen[g] = i;
                rows_below[g].push(i);
                // i is an ancestor of `top`, so there is a parent
                g = root[colsn0[par[top]]];
            }
        }
    }
    struct SupernodeRows {
        first: usize,
        last: usize,
        rows: Vec<usize>,
    }
    let mut out: Vec<SupernodeRows> = if root.iter().enumerate().all(|(s, &r)| r == s) {
        supernode_columns
            .iter()
            .zip(rows_below)
            .map(|(t, below)| {
                let mut rows = Vec::with_capacity(t.nrows);
                rows.extend(t.first..t.last);
                rows.extend(below);
                SupernodeRows { first: t.first, last: t.last, rows }
            })
            .collect()
    } else {
        // new column order: surviving supernodes in order, each preceded by the
        // columns of its absorbed members (ascending = children before parents)
        let mut at = vec![0usize; nsn0 + 1];
        for s in 0..nsn0 {
            at[root[s] + 1] += 1;
        }
        for s in 0..nsn0 {
            at[s + 1] += at[s];
        }
        let member_p = at.clone();
        let mut member_i = vec![0usize; nsn0];
        for s in 0..nsn0 {
            member_i[at[root[s]]] = s;
            at[root[s]] += 1;
        }
        let mut order = Vec::with_capacity(m); // final -> current
        let mut groups = Vec::new();
        for s in 0..nsn0 {
            if root[s] != s {
                continue;
            }
            let f = order.len();
            for &t in &member_i[member_p[s]..member_p[s + 1]] {
                order.extend(supernode_columns[t].first..supernode_columns[t].last);
            }
            groups.push((f, order.len(), s));
        }
        let mut sigma = vec![0usize; m]; // current -> final
        for (k, &c) in order.iter().enumerate() {
            sigma[c] = k;
        }
        perm = order.iter().map(|&c| perm[c]).collect();
        for (k, &o) in perm.iter().enumerate() {
            inv[o] = k;
        }
        par = order
            .iter()
            .map(|&c| {
                let p = par[c];
                if p == NONE { NONE } else { sigma[p] }
            })
            .collect();
        groups
            .into_iter()
            .map(|(f, l, s)| {
                // the rows below are ancestors of the group, and the new order keeps
                // ancestors in order: no sort
                let mut rows = Vec::with_capacity(l - f + rows_below[s].len());
                rows.extend(f..l);
                rows.extend(rows_below[s].iter().map(|&x| sigma[x]));
                debug_assert!(rows.windows(2).all(|w| w[0] < w[1]));
                SupernodeRows { first: f, last: l, rows }
            })
            .collect()
    };
    lap("absorb");
    // --- order the columns inside each supernode so that children's update rows land
    // in long contiguous runs of the parent front (cheaper extend-add). Any order of a
    // supernode's own columns is valid: its diagonal block is dense, so the fill is
    // unchanged. Columns are sorted lexicographically by the set of children (largest
    // update first) whose rows contain them: the biggest child gets one run, the next
    // at most two, and so on.
    {
        let mut colsn = vec![0usize; m];
        for (s, t) in out.iter().enumerate() {
            for j in t.first..t.last {
                colsn[j] = s;
            }
        }
        let mut kids_of: Vec<Vec<usize>> = vec![Vec::new(); out.len()];
        for (s, t) in out.iter().enumerate() {
            let p = par[t.last - 1];
            if p != NONE {
                kids_of[colsn[p]].push(s);
            }
        }
        let mut sigma: Vec<usize> = (0..m).collect(); // current -> new
        let mut changed = false;
        let mut memb: Vec<Vec<u32>> = Vec::new();
        for (s, t) in out.iter().enumerate() {
            let k = t.last - t.first;
            if k < 4 || kids_of[s].is_empty() {
                continue;
            }
            let mut kids = kids_of[s].clone();
            let upd = |c: usize| {
                let u = out[c].rows.len() - (out[c].last - out[c].first);
                u * u
            };
            kids.sort_by_key(|&c| std::cmp::Reverse(upd(c)));
            memb.clear();
            memb.resize(k, Vec::new());
            for (rank, &c) in kids.iter().enumerate() {
                let ck = out[c].last - out[c].first;
                for &r in &out[c].rows[ck..] {
                    if r >= t.first && r < t.last {
                        memb[r - t.first].push(rank as u32);
                    }
                }
            }
            let mut idx: Vec<usize> = (0..k).collect();
            idx.sort_by(|&x, &y| {
                let (a, b) = (&memb[x], &memb[y]);
                for (u, v) in a.iter().zip(b.iter()) {
                    if u != v {
                        return u.cmp(v);
                    }
                }
                b.len().cmp(&a.len()).then(x.cmp(&y))
            });
            for (newpos, &old) in idx.iter().enumerate() {
                if newpos != old {
                    changed = true;
                }
                sigma[t.first + old] = t.first + newpos;
            }
        }
        if changed {
            let mut order = vec![0usize; m]; // new -> current
            for c in 0..m {
                order[sigma[c]] = c;
            }
            perm = order.iter().map(|&c| perm[c]).collect();
            for (k, &o) in perm.iter().enumerate() {
                inv[o] = k;
            }
            // parents: a chain inside each supernode, the last column keeps the
            // supernode's parent
            let old_par = par.clone();
            for t in out.iter_mut() {
                for j in t.first..t.last - 1 {
                    par[j] = j + 1;
                }
                let p_sn_last = {
                    // parent pointer of the supernode (its old last column's parent)
                    let mut best = NONE;
                    for j in t.first..t.last {
                        let q = old_par[order[j]];
                        if q != NONE && (q < t.first || q >= t.last) {
                            best = sigma[q];
                        }
                    }
                    best
                };
                par[t.last - 1] = p_sn_last;
                for r in t.rows.iter_mut() {
                    *r = sigma[*r];
                }
                t.rows.sort_unstable();
            }
        }
    }
    lap("lex order");
    // --- supernode tree
    let mut col_sn = vec![0usize; m];
    for (s, t) in out.iter().enumerate() {
        for j in t.first..t.last {
            col_sn[j] = s;
        }
    }
    let mut supernodes: Vec<Supernode> = out
        .into_iter()
        .map(|t| Supernode {
            first: t.first,
            last: t.last,
            rows: t.rows,
            children: vec![],
            parent: NONE,
            flops: 0.0,
            relative_map: vec![],
            relative_runs: vec![],
            assembly: vec![],
        })
        .collect();
    let n_supernodes = supernodes.len();
    fits_positions(supernodes.iter().map(|s| s.rows.len()).max().unwrap_or(0))?;
    for s in 0..n_supernodes {
        let p = par[supernodes[s].last - 1];
        if p != NONE {
            supernodes[s].parent = col_sn[p];
            let ps = col_sn[p];
            supernodes[ps].children.push(s);
        }
    }
    // relative_map of each child's update rows into the parent's front.
    // The positions of a parent's rows are written once for all its children: the root
    // front of a technology matrix has thousands of rows and thousands of children.
    let mut pos = vec![NONE; m];
    for p in 0..n_supernodes {
        if supernodes[p].children.is_empty() {
            continue;
        }
        for (t, &r) in supernodes[p].rows.iter().enumerate() {
            pos[r] = t;
        }
        for ci in 0..supernodes[p].children.len() {
            let s = supernodes[p].children[ci];
            let k = supernodes[s].last - supernodes[s].first;
            let relative_map: Vec<u32> = supernodes[s].rows[k..]
                .iter()
                .map(|&r| {
                    debug_assert!(pos[r] != NONE);
                    pos[r] as u32
                })
                .collect();
            let mut runs: Vec<(u32, u32, u32)> = Vec::new();
            for (ii, &t) in relative_map.iter().enumerate() {
                match runs.last_mut() {
                    Some(r) if r.1 + r.2 == t && r.0 + r.2 == ii as u32 => r.2 += 1,
                    _ => runs.push((ii as u32, t, 1)),
                }
            }
            supernodes[s].relative_runs = runs;
            supernodes[s].relative_map = relative_map;
        }
        for &r in &supernodes[p].rows {
            pos[r] = NONE;
        }
    }
    lap("relmap");
    // assembly lists of original entries (new numbering)
    for s in 0..n_supernodes {
        for (t, &r) in supernodes[s].rows.iter().enumerate() {
            pos[r] = t;
        }
        let (f, l) = (supernodes[s].first, supernodes[s].last);
        let r = supernodes[s].rows.len();
        let mut assembly = Vec::new();
        // columns of the supernode: entries with row >= f
        for c in f..l {
            let oc = perm[c];
            for p in colptr[oc]..colptr[oc + 1] {
                let i = inv[rowidx[p]];
                if i >= f {
                    assembly.push(((pos[i] + (c - f) * r) as u32, p as u32));
                }
            }
        }
        supernodes[s].assembly = assembly;
        for &rr in &supernodes[s].rows {
            pos[rr] = NONE;
        }
    }
    // row entries (c in supernode, j >= last): need row access, i.e. scan columns j
    for j in 0..m {
        let oj = perm[j];
        for p in colptr[oj]..colptr[oj + 1] {
            let i = inv[rowidx[p]];
            if i < j {
                let s = col_sn[i];
                if j >= supernodes[s].last {
                    // position of column j inside the front: find in rows (sorted)
                    let t = supernodes[s].rows.binary_search(&j).expect("symmetric structure");
                    let r = supernodes[s].rows.len();
                    let row = i - supernodes[s].first;
                    supernodes[s].assembly.push(((row + t * r) as u32, p as u32));
                }
            }
        }
    }
    lap("assembly lists");
    let mut max_front = 0;
    let mut entries = 0;
    let mut flops = 0.0;
    for s in supernodes.iter_mut() {
        let r = s.rows.len();
        let k = s.last - s.first;
        max_front = max_front.max(r);
        entries += r * k + k * (r - k);
        let (rf, kf) = (r as f64, k as f64);
        s.flops = 2.0 * (rf - kf) * (rf - kf) * kf
            + 2.0 * kf * kf * (rf - kf)
            + 2.0 / 3.0 * kf * kf * kf
            + rf * rf;
        flops += s.flops;
    }
    Ok(MultifrontalSymbolic {
        m,
        perm,
        n_supernodes,
        supernodes,
        max_front,
        factor_entries: entries,
        flops,
        dense: false,
    })
}

#[cfg(test)]
mod tests {
    use super::analyze;

    /// A pattern with its diagonal: column j also holds row i when `link(i, j)`.
    fn pattern(m: usize, link: impl Fn(usize, usize) -> bool) -> (Vec<usize>, Vec<usize>) {
        let mut bp = vec![0];
        let mut bi = Vec::new();
        for j in 0..m {
            bi.extend((0..m).filter(|&i| i == j || link(i, j)));
            bp.push(bi.len());
        }
        (bp, bi)
    }

    /// The pattern with rows and columns in the order AMD gives.
    fn in_amd_order(m: usize, bp: &[usize], bi: &[usize]) -> (Vec<usize>, Vec<usize>) {
        let fwd = crate::amd::order(m, bp, bi, 1.0, true).unwrap();
        let mut pos = vec![0; m];
        for (k, &o) in fwd.iter().enumerate() {
            pos[o] = k;
        }
        let mut np = vec![0];
        let mut ni = Vec::new();
        for &o in &fwd {
            let mut col: Vec<usize> = bi[bp[o]..bp[o + 1]].iter().map(|&i| pos[i]).collect();
            col.sort_unstable();
            ni.extend(col);
            np.push(ni.len());
        }
        (np, ni)
    }

    /// The rows below the diagonal of each column of L when the pattern, taken with its
    /// transpose and renumbered by `perm` (new -> old), is eliminated column by column.
    fn eliminated(m: usize, bp: &[usize], bi: &[usize], perm: &[usize]) -> Vec<Vec<usize>> {
        let mut inv = vec![0; m];
        for (k, &o) in perm.iter().enumerate() {
            inv[o] = k;
        }
        let mut linked = vec![false; m * m];
        for j in 0..m {
            for &i in &bi[bp[j]..bp[j + 1]] {
                linked[inv[i] * m + inv[j]] = true;
                linked[inv[j] * m + inv[i]] = true;
            }
        }
        let mut below = Vec::new();
        for j in 0..m {
            let rows: Vec<usize> = (j + 1..m).filter(|&i| linked[i * m + j]).collect();
            for &a in &rows {
                for &b in &rows {
                    linked[a * m + b] = true;
                }
            }
            below.push(rows);
        }
        below
    }

    /// The fronts are sized without listing the columns of L, and their rows are listed
    /// afterwards from the tree. Whatever supernodes come out, each front must hold its
    /// own columns and exactly the rows that elimination leaves below its last column.
    #[test]
    fn each_front_lists_the_rows_elimination_leaves_below_it() {
        let mut patterns: Vec<(String, usize, Vec<usize>, Vec<usize>)> = Vec::new();
        for m in [1, 2, 7, 90] {
            // a band, a few long links, and a hub that most columns use
            let (bp, bi) = pattern(m, |i, j| {
                i.abs_diff(j) == 1 || (3 * i + 5 * j) % 11 == 0 || (i == m / 2 && j % 3 != 0)
            });
            patterns.push((format!("band and hub {m}"), m, bp, bi));
            // a forest: each row linked to one earlier row, or to none
            let (bp, bi) = pattern(m, |i, j| j > 0 && j % 7 != 0 && i == (j * 7919 + 13) % j);
            patterns.push((format!("forest {m}"), m, bp, bi));
            // no link at all
            let (bp, bi) = pattern(m, |_, _| false);
            patterns.push((format!("diagonal {m}"), m, bp, bi));
        }
        // grids w wide, each point linked to the next one and to the one below, one way
        // only; and the synthetic technology matrix. In the order AMD gives, as the solver
        // analyzes its blocks: the tree branches, and a row's path crosses many supernodes.
        for (w, m) in [(8, 64), (12, 144), (15, 210)] {
            let (bp, bi) = pattern(m, |i, j| i == j + w || (i == j + 1 && i % w != 0));
            let (bp, bi) = in_amd_order(m, &bp, &bi);
            patterns.push((format!("grid {w} wide, {m}"), m, bp, bi));
        }
        for seed in [3, 4] {
            let a = crate::synth::eco(260, seed, &crate::synth::EcoParams::default());
            patterns.push((format!("eco {seed}"), a.n(), a.colptr().to_vec(), a.rowidx().to_vec()));
            let (bp, bi) = in_amd_order(a.n(), a.colptr(), a.rowidx());
            patterns.push((format!("eco {seed} in AMD order"), a.n(), bp, bi));
        }
        for (label, m, bp, bi) in &patterns {
            let sym = analyze(*m, bp, bi).unwrap();
            let below = eliminated(*m, bp, bi, &sym.perm);
            let mut next = 0;
            for s in &sym.supernodes {
                assert_eq!(s.first, next, "{label}: the supernodes do not follow each other");
                next = s.last;
                let k = s.last - s.first;
                assert!(
                    s.rows[..k].iter().copied().eq(s.first..s.last),
                    "{label}: columns {}..{}",
                    s.first,
                    s.last
                );
                assert_eq!(
                    s.rows[k..],
                    below[s.last - 1],
                    "{label}: rows below column {}",
                    s.last - 1
                );
            }
            assert_eq!(next, *m, "{label}: a column is in no supernode");
        }
    }

    /// A hub linked with every other product, eliminated first, is a front of all rows. One
    /// row more than 32 bits can index is an error: the positions would wrap, and entries be
    /// added to others.
    #[test]
    fn a_front_beyond_32_bit_positions_is_an_error() {
        let hub_first = |m: usize| {
            let mut colptr = vec![0usize];
            let mut rowidx: Vec<usize> = (0..m).collect();
            colptr.push(m);
            for j in 1..m {
                rowidx.extend([0, j]);
                colptr.push(rowidx.len());
            }
            analyze(m, &colptr, &rowidx)
        };
        assert_eq!(hub_first(1 << 16).unwrap().max_front, 1 << 16);
        let refused = hub_first((1 << 16) + 1).map(|sym| sym.max_front);
        assert!(refused.as_ref().is_err_and(|why| why.contains("too large")), "{refused:?}");
    }
}
