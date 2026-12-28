//! The upstream tree of the benchmark (`workloads::upstream_tree`): by hand, against the
//! tree openLCA builds with one solve per process, and with a total that fails.

use fastlca::solver::{Csc, Error, Factorization, Options, Precision, Symbolic};
use fastlca::{CharacterizedInterventions, impact_intensities};
use fastlca_benchmark::workloads::upstream_tree;
use fastlca_test_matrices as test_matrices;
use std::collections::HashMap;

fn factorized(a: &Csc) -> Factorization {
    Symbolic::new(a, &Options::new(Precision::F64)).unwrap().factor(a).unwrap()
}

/// openLCA's `totalImpactOfOne`: one forward solve per distinct process, cached, then the
/// indicator row of C·B applied to it. A solve that fails is not cached.
fn total_impact_of_one<'a>(
    lu: &'a Factorization,
    cb: &'a CharacterizedInterventions,
    indicator: usize,
) -> impl FnMut(usize) -> Result<f64, Error> + 'a {
    let mut cache: HashMap<usize, f64> = HashMap::new();
    let (n, q) = (lu.n(), cb.indicators());
    move |j: usize| {
        if let Some(&total) = cache.get(&j) {
            return Ok(total);
        }
        let mut x = vec![0f64; n];
        x[j] = 1.0;
        lu.solve(&mut x)?;
        let total = (0..n).map(|i| cb.values()[i * q + indicator] * x[i]).sum();
        cache.insert(j, total);
        Ok(total)
    }
}

/// The upstream tree read from the intensity matrix is the tree openLCA builds with one
/// solve per process.
#[test]
fn upstream_tree_from_impact_intensities_matches_per_process_solves() {
    let a = test_matrices::eco(1200, 82, &test_matrices::EcoParams::default());
    let (n, q, indicator) = (a.n(), 3, 1);
    let values = test_matrices::impacts(n, q, 200, 6);
    let imp = CharacterizedInterventions::new(q, values).unwrap();
    let s = factorized(&a);
    let lam = impact_intensities(&s, &imp).unwrap();
    for (root, max_nodes) in [(n / 2, 1), (n / 2, 400), (n - 1, 400)] {
        let (fast, fast_nodes) =
            upstream_tree(&a, root, 2.5, max_nodes, |j| Ok(lam[j * q + indicator])).unwrap();
        let (slow, slow_nodes) =
            upstream_tree(&a, root, 2.5, max_nodes, total_impact_of_one(&s, &imp, indicator))
                .unwrap();
        assert_eq!(fast_nodes, slow_nodes, "root {root}");
        assert!(fast_nodes <= max_nodes);
        assert!(
            (fast - slow).abs() <= 1e-9 * slow.abs(),
            "root {root}, {max_nodes} nodes: {fast} vs {slow}"
        );
    }
}

/// A supply chain worked by hand. Per run, process 0 makes 2 of product 0 from 1 of
/// product 1 and 4 of product 2; process 1 makes 1 of product 1 from 0.5 of product 2;
/// process 2 makes 4 of product 2 from 1 of product 3; process 3 makes 1 of product 3.
/// One unit of each product has a total impact of 10, 3, 1 and 2.
///
/// A demand of 6 of product 0:
///
/// ```text
/// product 0: 6        → 60
/// ├─ product 1: 3     →  9
/// │  └─ product 2: 1.5    → 1.5
/// │     └─ product 3: 0.375   → 0.75
/// └─ product 2: 12    → 12
///    └─ product 3: 3      → 6
/// ```
#[test]
fn upstream_tree_expands_the_largest_contribution_first() {
    let a = Csc::from_triplets(
        4,
        vec![
            (0, 0, 2.0),
            (1, 0, -1.0),
            (2, 0, -4.0),
            (1, 1, 1.0),
            (2, 1, -0.5),
            (2, 2, 4.0),
            (3, 2, -1.0),
            (3, 3, 1.0),
        ],
    );
    let total = [10.0, 3.0, 1.0, 2.0];
    let tree = |max_nodes: usize| upstream_tree(&a, 0, 6.0, max_nodes, |j| Ok(total[j])).unwrap();
    assert_eq!(tree(1), (60.0, 1), "the root alone");
    assert_eq!(tree(3), (81.0, 3), "the root and its two inputs");
    // the fourth node is under product 2 (12), not under product 1 (9)
    assert_eq!(tree(4), (87.0, 4));
    assert_eq!(tree(100), (89.25, 6), "the whole tree");
}

/// The tree stops at the node whose total failed, and says why.
#[test]
fn a_failed_total_is_the_error_of_the_tree() {
    // the first product cannot be supplied in f64 (see `accuracy` in the solver's tests)
    let a = Csc::from_triplets(2, vec![(0, 0, 1e-310), (1, 1, 2.0)]);
    let imp = CharacterizedInterventions::new(1, vec![1.0, 1.0]).unwrap();
    let lu = factorized(&a);
    assert!(matches!(
        upstream_tree(&a, 0, 1.0, 10, total_impact_of_one(&lu, &imp, 0)),
        Err(Error::AccuracyNotReached { .. })
    ));
    assert!(upstream_tree(&a, 1, 1.0, 10, total_impact_of_one(&lu, &imp, 0)).is_ok());
}
