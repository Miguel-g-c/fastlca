//! Two measures of a matrix that the tests and the benchmarks compare a solver with: the
//! infinity norm, for normwise backward errors, and the strongly connected components,
//! which are the diagonal blocks of a block triangular form.

use fastlca_solver::Csc;

/// Infinity norm (max absolute row sum).
pub fn norm_inf(a: &Csc) -> f64 {
    let values = a.values();
    let mut r = vec![0f64; a.n()];
    for (p, &i) in a.rowidx().iter().enumerate() {
        r[i] += values[p].abs();
    }
    r.into_iter().fold(0.0, f64::max)
}

/// Strongly connected components of the directed graph j -> i for each a_ij != 0
/// (iterative Tarjan). Returns (largest component size, number of components).
pub fn scc(a: &Csc) -> (usize, usize) {
    let n = a.n();
    let (colptr, rowidx) = (a.colptr(), a.rowidx());
    const UNSET: usize = usize::MAX;
    let mut index = vec![UNSET; n];
    let mut low = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut stack = Vec::new();
    let mut call: Vec<(usize, usize)> = Vec::new();
    let mut counter = 0;
    let (mut largest, mut count) = (0, 0);
    for s in 0..n {
        if index[s] != UNSET {
            continue;
        }
        call.push((s, colptr[s]));
        index[s] = counter;
        low[s] = counter;
        counter += 1;
        stack.push(s);
        on_stack[s] = true;
        while let Some(&mut (v, ref mut p)) = call.last_mut() {
            if *p < colptr[v + 1] {
                let w = rowidx[*p];
                *p += 1;
                if index[w] == UNSET {
                    index[w] = counter;
                    low[w] = counter;
                    counter += 1;
                    stack.push(w);
                    on_stack[w] = true;
                    call.push((w, colptr[w]));
                } else if on_stack[w] {
                    low[v] = low[v].min(index[w]);
                }
            } else {
                call.pop();
                if let Some(&(u, _)) = call.last() {
                    low[u] = low[u].min(low[v]);
                }
                if low[v] == index[v] {
                    let mut size = 0;
                    loop {
                        let w = stack.pop().unwrap();
                        on_stack[w] = false;
                        size += 1;
                        if w == v {
                            break;
                        }
                    }
                    largest = largest.max(size);
                    count += 1;
                }
            }
        }
    }
    (largest, count)
}
