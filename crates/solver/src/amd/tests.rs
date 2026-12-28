use super::{Int, fits, fits_workspace, order};

/// Column j holds row i when i = j, when 3i + 5j is a multiple of 11, or when
/// i = (j² + 1) mod n.
fn formula(n: usize) -> (Vec<usize>, Vec<usize>) {
    let mut colptr = vec![0];
    let mut rowidx = Vec::new();
    for j in 0..n {
        rowidx.extend(
            (0..n).filter(|&i| i == j || (3 * i + 5 * j) % 11 == 0 || i == (j * j + 1) % n),
        );
        colptr.push(rowidx.len());
    }
    (colptr, rowidx)
}

/// The pattern of a symmetric matrix from the links of its graph, with the diagonal.
fn graph(n: usize, links: &[(usize, usize)]) -> (Vec<usize>, Vec<usize>) {
    let mut cols: Vec<Vec<usize>> = (0..n).map(|j| vec![j]).collect();
    for &(a, b) in links {
        cols[a].push(b);
        cols[b].push(a);
    }
    let mut colptr = vec![0];
    let mut rowidx = Vec::new();
    for col in &mut cols {
        col.sort_unstable();
        rowidx.extend_from_slice(col);
        colptr.push(rowidx.len());
    }
    (colptr, rowidx)
}

/// The k × k grid: each point linked to its four neighbors.
fn grid(k: usize) -> (Vec<usize>, Vec<usize>) {
    let mut links = Vec::new();
    for j in 0..k * k {
        if j % k + 1 < k {
            links.push((j, j + 1));
        }
        if j + k < k * k {
            links.push((j, j + k));
        }
    }
    graph(k * k, &links)
}

/// Zeros that become entries when the pattern, taken with its transpose, is eliminated
/// in the order `perm`: counted by eliminating it.
fn fill(n: usize, colptr: &[usize], rowidx: &[usize], perm: &[usize]) -> usize {
    let mut linked = vec![false; n * n];
    for j in 0..n {
        for &i in &rowidx[colptr[j]..colptr[j + 1]] {
            linked[i * n + j] = true;
            linked[j * n + i] = true;
        }
    }
    let mut gone = vec![false; n];
    let mut fill = 0;
    for &k in perm {
        gone[k] = true;
        let left: Vec<usize> =
            (0..n).filter(|&i| i != k && !gone[i] && linked[i * n + k]).collect();
        for &a in &left {
            for &b in &left {
                if a < b && !linked[a * n + b] {
                    linked[a * n + b] = true;
                    linked[b * n + a] = true;
                    fill += 1;
                }
            }
        }
    }
    fill
}

fn assert_permutation(label: &str, n: usize, perm: &[usize]) {
    let mut seen = vec![false; n];
    assert_eq!(perm.len(), n, "{label}");
    for &i in perm {
        assert!(i < n && !seen[i], "{label}: row {i} is out of range or ordered twice");
        seen[i] = true;
    }
}

/// What SuiteSparse AMD 3.3.4 returns for these patterns.
#[test]
fn gives_the_orders_of_suitesparse_on_known_patterns() {
    let (cp, ri) = formula(24);
    assert_eq!(
        order(24, &cp, &ri, 1.0, true).unwrap(),
        [22, 11, 0, 23, 12, 1, 3, 14, 9, 20, 8, 19, 4, 15, 16, 21, 2, 5, 6, 7, 10, 13, 17, 18]
    );
    assert_eq!(
        order(24, &cp, &ri, 1.0, false).unwrap(),
        [22, 11, 0, 12, 1, 23, 3, 14, 9, 20, 8, 19, 4, 15, 16, 21, 7, 10, 18, 2, 5, 13, 17, 6]
    );
    // three rows are dense here
    let (cp, ri) = formula(60);
    let expected = [
        3, 36, 47, 14, 58, 7, 18, 29, 40, 43, 32, 54, 11, 44, 55, 33, 0, 22, 4, 56, 45, 34, 23, 12,
        59, 15, 48, 13, 24, 35, 46, 57, 8, 19, 30, 52, 1, 26, 5, 6, 9, 10, 16, 20, 21, 25, 27, 28,
        31, 37, 38, 39, 41, 42, 49, 53, 51, 2, 17, 50,
    ];
    assert_eq!(order(60, &cp, &ri, 1.0, true).unwrap(), expected);
}

/// A graph without a loop can be eliminated with no fill, leaves first, and a minimum
/// degree order does: a leaf has the lowest degree there is.
#[test]
fn a_tree_is_ordered_without_fill() {
    // a hub and eleven leaves; eliminating the hub first links the leaves to each other
    let star: Vec<(usize, usize)> = (1..12).map(|leaf| (0, leaf)).collect();
    let (cp, ri) = graph(12, &star);
    let natural: Vec<usize> = (0..12).collect();
    assert_eq!(fill(12, &cp, &ri, &natural), 55);
    assert_eq!(fill(12, &cp, &ri, &order(12, &cp, &ri, 1.0, true).unwrap()), 0);

    // each row linked to one earlier row
    let n = 300;
    let tree: Vec<(usize, usize)> = (1..n).map(|j| (j, (j * 7919 + 13) % j)).collect();
    let (cp, ri) = graph(n, &tree);
    for aggressive in [true, false] {
        let perm = order(n, &cp, &ri, -1.0, aggressive).unwrap();
        assert_permutation("tree", n, &perm);
        assert_eq!(fill(n, &cp, &ri, &perm), 0);
    }
}

/// Every path of the ordering: rows without a link, dense rows, the workspace
/// compacted (the grids, once each), jumbled columns.
#[test]
fn every_row_is_ordered_once() {
    let controls = [(1.0, true), (10.0, true), (1.0, false), (-1.0, true)];
    let mut patterns: Vec<(String, usize, Vec<usize>, Vec<usize>)> = Vec::new();
    patterns.push(("no row".into(), 0, vec![0], vec![]));
    patterns.push(("one row".into(), 1, vec![0, 1], vec![0]));
    patterns.push(("no entry".into(), 5, vec![0; 6], vec![]));
    for k in [3, 10, 25] {
        let (cp, ri) = grid(k);
        patterns.push((format!("grid {k}"), k * k, cp, ri));
    }
    for n in [20, 24, 60, 150, 400] {
        let (cp, ri) = formula(n);
        patterns.push((format!("formula {n}"), n, cp, ri));
    }
    // a hub above every threshold, and rows that link to nothing
    let star: Vec<(usize, usize)> = (1..90).map(|leaf| (0, leaf)).collect();
    let (cp, ri) = graph(100, &star);
    patterns.push(("star".into(), 100, cp, ri));
    // unsorted columns with a repeated row
    patterns.push(("jumbled".into(), 4, vec![0, 3, 5, 8, 9], vec![2, 0, 2, 3, 1, 1, 0, 1, 3]));
    for seed in [1, 2] {
        let a = crate::synth::eco(1500, seed, &crate::synth::EcoParams::default());
        patterns.push((format!("eco {seed}"), a.n(), a.colptr().to_vec(), a.rowidx().to_vec()));
    }
    for (label, n, cp, ri) in &patterns {
        for (dense, aggressive) in controls {
            assert_permutation(label, *n, &order(*n, cp, ri, dense, aggressive).unwrap());
        }
    }
}

#[test]
fn rejects_a_row_outside_the_matrix() {
    let why = order(3, &[0, 1, 3, 4], &[0, 1, 3, 2], 1.0, true).unwrap_err();
    assert!(why.contains("row 3 in column 1"), "{why}");
}

/// AMD's integers are 32-bit: the limits are those of `amd_order`, and beyond them the
/// ordering is an error, not a panic.
#[test]
fn a_pattern_beyond_32_bit_integers_is_an_error() {
    // Int::MAX / 4 = 536,870,911
    let limit = Int::MAX as usize / 4;
    assert!(fits(limit - 1, limit - 1).is_ok());
    for (n, nz) in [(limit, 10), (10, limit), (1 << 40, 1 << 40)] {
        assert!(fits(n, nz).is_err_and(|why| why.contains("too large")), "{n} {nz}");
    }
    let n = 1000;
    assert!(fits_workspace(n, Int::MAX as usize - 6 * n - 1).is_ok());
    assert!(fits_workspace(n, Int::MAX as usize - 6 * n).is_err());
    assert!(fits_workspace(n, usize::MAX).is_err());
}
