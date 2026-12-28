//! The alignment of the rows: the permutation that puts a non-zero entry of every column
//! on the diagonal, for a matrix whose rows and columns do not come in the same order.

use crate::matrix::{Csc, CscRef, all_finite};

/// P·A for the row permutation `perm` (row i goes to `perm[i]`), rows sorted, and where
/// each value comes from.
pub(crate) fn permute_rows(a: CscRef, perm: &[usize]) -> (Csc, Vec<usize>) {
    let n = a.n;
    let mut colptr = vec![0usize; n + 1];
    let (mut rowidx, mut vals, mut value_source) =
        (Vec::with_capacity(a.nnz()), Vec::with_capacity(a.nnz()), Vec::with_capacity(a.nnz()));
    for j in 0..n {
        let mut entries: Vec<(usize, usize)> =
            (a.colptr[j]..a.colptr[j + 1]).map(|p| (perm[a.rowidx[p]], p)).collect();
        entries.sort_unstable();
        for (i, p) in entries {
            rowidx.push(i);
            vals.push(a.values[p]);
            value_source.push(p);
        }
        colptr[j + 1] = rowidx.len();
    }
    (Csc { n, colptr, rowidx, values: vals }, value_source)
}

/// Row permutation that puts a non-zero entry of every column on the diagonal, when the
/// diagonal is not there already: None if every column has a non-zero diagonal entry.
/// Err when no such permutation exists (structurally singular).
///
/// The permutation is the maximum-product matching (the one MC64 computes, by shortest
/// augmenting paths on c_ij = ln max_i|a_ij| − ln|a_ij| with dual variables): scaled by
/// its duals the matrix has ones on the diagonal and nothing larger off it, which is the
/// shape the diagonal-pivot elimination is accurate on. For a row-permuted technology
/// matrix it recovers the reference products.
pub(crate) fn align_rows(a: CscRef, force: bool) -> Result<Option<Vec<usize>>, ()> {
    let n = a.n;
    let has_diagonal =
        |j: usize| (a.colptr[j]..a.colptr[j + 1]).any(|p| a.rowidx[p] == j && a.values[p] != 0.0);
    if !force && (0..n).all(has_diagonal) {
        return Ok(None);
    }
    const NONE: usize = usize::MAX;
    // costs, by column
    let mut cost = vec![f64::INFINITY; a.nnz()];
    for j in 0..n {
        let column_max =
            (a.colptr[j]..a.colptr[j + 1]).map(|p| a.values[p].abs()).fold(0f64, f64::max);
        if !(column_max > 0.0) || !column_max.is_finite() {
            return Err(());
        }
        for p in a.colptr[j]..a.colptr[j + 1] {
            let v = a.values[p].abs();
            if v > 0.0 && v.is_finite() {
                cost[p] = (column_max / v).ln();
            }
        }
    }
    // dual start: u_i = min_j c_ij, v_j = min_i (c_ij − u_i); greedy matching on tight edges
    let mut u = vec![f64::INFINITY; n];
    for (p, &i) in a.rowidx.iter().enumerate() {
        u[i] = u[i].min(cost[p]);
    }
    if !all_finite(&u) {
        return Err(()); // an empty row
    }
    let mut v = vec![0f64; n];
    let mut row_of = vec![NONE; n];
    let mut col_of = vec![NONE; n];
    let mut matched_cost = vec![0f64; n]; // cost of the matched entry of each row
    for j in 0..n {
        let mut best = (f64::INFINITY, NONE, 0f64);
        let mut vj = f64::INFINITY;
        for p in a.colptr[j]..a.colptr[j + 1] {
            let i = a.rowidx[p];
            let reduced_cost = cost[p] - u[i];
            vj = vj.min(reduced_cost);
            if col_of[i] == NONE && reduced_cost < best.0 {
                best = (reduced_cost, i, cost[p]);
            }
        }
        v[j] = vj;
        if best.1 != NONE && best.0 <= vj {
            row_of[j] = best.1;
            col_of[best.1] = j;
            matched_cost[best.1] = best.2;
        }
    }
    // shortest augmenting paths
    let mut d = vec![f64::INFINITY; n];
    let mut path_column = vec![NONE; n];
    let mut path_cost = vec![0f64; n];
    let mut scanned = vec![false; n];
    let mut heap: std::collections::BinaryHeap<(std::cmp::Reverse<u64>, usize)> =
        std::collections::BinaryHeap::new();
    let key = |x: f64| std::cmp::Reverse(x.max(0.0).to_bits()); // non-negative f64 order by bits
    for j0 in 0..n {
        if row_of[j0] != NONE {
            continue;
        }
        let mut touched: Vec<usize> = Vec::new();
        let mut done: Vec<usize> = Vec::new();
        heap.clear();
        for p in a.colptr[j0]..a.colptr[j0 + 1] {
            let i = a.rowidx[p];
            let distance = cost[p] - u[i] - v[j0];
            if distance < d[i] {
                if d[i] == f64::INFINITY {
                    touched.push(i);
                }
                d[i] = distance;
                path_column[i] = j0;
                path_cost[i] = cost[p];
                heap.push((key(distance), i));
            }
        }
        let mut sink = NONE;
        let mut path_length = f64::INFINITY;
        while let Some((_, i)) = heap.pop() {
            if scanned[i] {
                continue;
            }
            let distance_i = d[i];
            scanned[i] = true;
            done.push(i);
            if col_of[i] == NONE {
                sink = i;
                path_length = distance_i;
                break;
            }
            let j = col_of[i];
            for p in a.colptr[j]..a.colptr[j + 1] {
                let next_row = a.rowidx[p];
                if scanned[next_row] {
                    continue;
                }
                let distance = distance_i + cost[p] - u[next_row] - v[j];
                if distance < d[next_row] {
                    if d[next_row] == f64::INFINITY {
                        touched.push(next_row);
                    }
                    d[next_row] = distance;
                    path_column[next_row] = j;
                    path_cost[next_row] = cost[p];
                    heap.push((key(distance), next_row));
                }
            }
        }
        if sink == NONE {
            return Err(());
        }
        for &i in &done {
            u[i] += d[i] - path_length;
        }
        // flip the path
        let mut i = sink;
        loop {
            let j = path_column[i];
            let prev = row_of[j];
            row_of[j] = i;
            col_of[i] = j;
            matched_cost[i] = path_cost[i];
            if j == j0 {
                break;
            }
            i = prev;
        }
        for &i in &done {
            let j = col_of[i];
            if j != NONE {
                v[j] = matched_cost[i] - u[i];
            }
        }
        for &i in &touched {
            d[i] = f64::INFINITY;
            scanned[i] = false;
        }
    }
    // row i goes to position (column) col_of[i]
    if col_of.iter().enumerate().all(|(i, &j)| i == j) {
        return Ok(None);
    }
    Ok(Some(col_of))
}
