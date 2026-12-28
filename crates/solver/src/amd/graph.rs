//! From the pattern of a matrix to the graph of A + Aᵀ: `amd_valid.c`, `amd_preprocess.c`,
//! `amd_aat.c` and `amd_1.c`.
//!
//! Part of the port of SuiteSparse AMD, under the terms at the top of `amd.rs`.

use super::Int;

/// `amd_valid`: an error unless (`ap`, `ai`) is the pattern of an n × n matrix. True if a
/// column is unsorted or holds a row twice ("jumbled").
pub(super) fn valid(n: usize, ap: &[usize], ai: &[usize]) -> Result<bool, String> {
    if ap.len() <= n {
        return Err(format!("amd: {} column pointers for {n} columns", ap.len()));
    }
    if ap[0] != 0 {
        return Err("amd: the column pointers do not start at 0".into());
    }
    if ap[n] > ai.len() {
        return Err("amd: the column pointers end after the row indices".into());
    }
    let mut jumbled = false;
    for j in 0..n {
        let (p1, p2) = (ap[j], ap[j + 1]);
        if p1 > p2 {
            return Err(format!("amd: the column pointers decrease at column {j}"));
        }
        let mut ilast = None;
        for &i in &ai[p1..p2] {
            if i >= n {
                return Err(format!("amd: row {i} in column {j} of a matrix of {n} rows"));
            }
            if ilast.is_some_and(|l| i <= l) {
                jumbled = true;
            }
            ilast = Some(i);
        }
    }
    Ok(jumbled)
}

/// `amd_preprocess`: R = Aᵀ with sorted columns and no repeated entry.
pub(super) fn preprocess(n: usize, ap: &[usize], ai: &[usize]) -> (Vec<usize>, Vec<usize>) {
    const NONE: usize = usize::MAX;
    // w[i]: entries of row i; flag[i] = j when row i was seen in column j
    let mut w = vec![0usize; n];
    let mut flag = vec![NONE; n];
    for j in 0..n {
        for &i in &ai[ap[j]..ap[j + 1]] {
            if flag[i] != j {
                w[i] += 1;
                flag[i] = j;
            }
        }
    }
    let mut rp = vec![0usize; n + 1];
    for i in 0..n {
        rp[i + 1] = rp[i] + w[i];
    }
    w.copy_from_slice(&rp[..n]);
    flag.fill(NONE);
    let mut ri = vec![0usize; rp[n]];
    for j in 0..n {
        for &i in &ai[ap[j]..ap[j + 1]] {
            if flag[i] != j {
                ri[w[i]] = j;
                w[i] += 1;
                flag[i] = j;
            }
        }
    }
    (rp, ri)
}

/// `amd_aat`: `len[i]` = entries of row i of A + Aᵀ without the diagonal; returns their
/// sum. The columns are sorted and without repeats. `tp` is workspace of size n.
pub(super) fn aat(n: usize, ap: &[usize], ai: &[usize], len: &mut [Int], tp: &mut [Int]) -> usize {
    len.fill(0);
    for k in 0..n {
        let (p1, p2) = (ap[k], ap[k + 1]);
        let mut p = p1;
        while p < p2 {
            // the part of column k above the diagonal
            let j = ai[p];
            if j < k {
                // A(j,k) is above the diagonal: A(j,k) and A(k,j) are in A + Aᵀ
                len[j] += 1;
                len[k] += 1;
                p += 1;
            } else if j == k {
                p += 1;
                break;
            } else {
                break;
            }
            // column j below its diagonal, from where the last scan stopped up to row k
            let pj2 = ap[j + 1];
            let mut pj = tp[j] as usize;
            while pj < pj2 {
                let i = ai[pj];
                if i < k {
                    // A(i,j) is below the diagonal and A(j,i) is not an entry
                    len[i] += 1;
                    len[j] += 1;
                    pj += 1;
                } else if i == k {
                    // A(k,j) below and A(j,k) above: counted already
                    pj += 1;
                    break;
                } else {
                    // for later, when k reaches i
                    break;
                }
            }
            tp[j] = pj as Int;
        }
        // the first entry of column k below the diagonal
        tp[k] = p as Int;
    }
    // what is left below the diagonal has no entry above to match
    for j in 0..n {
        for &i in &ai[tp[j] as usize..ap[j + 1]] {
            len[i] += 1;
            len[j] += 1;
        }
    }
    len.iter().map(|&l| l as usize).sum()
}

/// `amd_1`: writes the lists of A + Aᵀ into `iw`, row i at `pe[i]` with `len[i]` entries,
/// in the order the scan of `aat` meets them. Returns the first free position of `iw`.
/// `sp` and `tp` are workspace of size n.
#[allow(clippy::too_many_arguments)]
pub(super) fn amd_1(
    n: usize,
    ap: &[usize],
    ai: &[usize],
    len: &[Int],
    pe: &mut [Int],
    sp: &mut [Int],
    tp: &mut [Int],
    iw: &mut [Int],
) -> usize {
    let mut pfree = 0;
    for j in 0..n {
        pe[j] = pfree as Int;
        sp[j] = pfree as Int;
        pfree += len[j] as usize;
    }
    let mut push = |row: usize, col: usize| {
        iw[sp[row] as usize] = col as Int;
        sp[row] += 1;
    };
    for k in 0..n {
        let (p1, p2) = (ap[k], ap[k + 1]);
        let mut p = p1;
        while p < p2 {
            let j = ai[p];
            if j < k {
                push(j, k);
                push(k, j);
                p += 1;
            } else if j == k {
                p += 1;
                break;
            } else {
                break;
            }
            let pj2 = ap[j + 1];
            let mut pj = tp[j] as usize;
            while pj < pj2 {
                let i = ai[pj];
                if i < k {
                    push(i, j);
                    push(j, i);
                    pj += 1;
                } else if i == k {
                    pj += 1;
                    break;
                } else {
                    break;
                }
            }
            tp[j] = pj as Int;
        }
        tp[k] = p as Int;
    }
    for j in 0..n {
        for &i in &ai[tp[j] as usize..ap[j + 1]] {
            push(i, j);
            push(j, i);
        }
    }
    pfree
}
