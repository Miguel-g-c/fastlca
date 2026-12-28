//! The small LCA workloads, on [`LuSolver`]: every solver under test runs them. `fastlca`
//! has the intensities and the gradient on its own factorization, with errors as values;
//! here a solve that fails leaves NaN, which ends up in the result. The upstream tree is
//! here only.

use crate::interface::LuSolver;
use fastlca::CharacterizedInterventions;
use fastlca_solver::{Csc, Error};
use std::collections::{BinaryHeap, HashMap};

/// Λ (q × n, stored as λ[j * q + c]) via q transpose solves in one block (see
/// `fastlca::impact_intensities`).
pub fn impact_intensities(a: &Csc, s: &dyn LuSolver, imp: &CharacterizedInterventions) -> Vec<f64> {
    let (n, q) = (a.n(), imp.indicators());
    let mut blk = vec![0f64; n * q];
    for j in 0..n {
        for c in 0..q {
            blk[c * n + j] = imp.values()[j * q + c];
        }
    }
    s.solve(a, &mut blk, q, true);
    let mut intensities = vec![0f64; n * q];
    for c in 0..q {
        for j in 0..n {
            intensities[j * q + c] = blk[c * n + j];
        }
    }
    intensities
}

/// openLCA's `totalImpactOfOne`, for [`upstream_tree`]: one forward solve per distinct
/// process, cached, then the indicator row of C·B applied to it.
pub fn total_impact_of_one<'a>(
    a: &'a Csc,
    s: &'a dyn LuSolver,
    imp: &'a CharacterizedInterventions,
    indicator: usize,
) -> impl FnMut(usize) -> f64 + 'a {
    let mut cache: HashMap<usize, f64> = HashMap::new();
    move |j: usize| {
        *cache.entry(j).or_insert_with(|| {
            let mut x = vec![0f64; a.n()];
            x[j] = 1.0;
            s.solve(a, &mut x, 1, false);
            (0..a.n()).map(|i| imp.values()[i * imp.indicators() + indicator] * x[i]).sum()
        })
    }
}

/// The gradient of one score with respect to every coefficient of A, aligned with
/// `a.values()` (see `fastlca::score_gradient`).
pub fn score_gradient(
    a: &Csc,
    s: &dyn LuSolver,
    imp: &CharacterizedInterventions,
    demand: &[f64],
    indicator: usize,
) -> Vec<f64> {
    let n = a.n();
    let mut supply = demand.to_vec();
    s.solve(a, &mut supply, 1, false);
    let mut intensities: Vec<f64> =
        (0..n).map(|j| imp.values()[j * imp.indicators() + indicator]).collect();
    s.solve(a, &mut intensities, 1, true);
    let mut g = vec![0f64; a.nnz()];
    for j in 0..n {
        for p in a.colptr()[j]..a.colptr()[j + 1] {
            g[p] = -intensities[a.rowidx()[p]] * supply[j];
        }
    }
    g
}

#[derive(PartialEq)]
struct Candidate(f64, usize);
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Candidate {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&o.0).then(self.1.cmp(&o.1))
    }
}

/// Expands an upstream tree best-first (largest |result| first) until `max_nodes`
/// nodes exist, like openLCA's UpstreamTree/Sankey builders. `total_of(j)` gives
/// the total impact of one unit of process j's reference product; its first error ends
/// the expansion and is returned. Returns the sum of node results (checksum) and the
/// number of nodes, not the tree: what the benchmark times (`upstream`). Its tests are
/// `tests/upstream_tree.rs`.
pub fn upstream_tree(
    a: &Csc,
    root: usize,
    demand: f64,
    max_nodes: usize,
    mut total_of: impl FnMut(usize) -> Result<f64, Error>,
) -> Result<(f64, usize), Error> {
    let (colptr, rowidx, vals) = (a.colptr(), a.rowidx(), a.values());
    let diag = |j: usize| -> f64 {
        for p in colptr[j]..colptr[j + 1] {
            if rowidx[p] == j {
                return vals[p];
            }
        }
        0.0
    };
    let mut heap = BinaryHeap::new();
    let mut scaling = vec![demand / diag(root)];
    let mut index = vec![root];
    let root_res = total_of(root)? * demand;
    heap.push(Candidate(root_res.abs(), 0));
    let mut nodes = 1;
    let mut checksum = root_res;
    while let Some(Candidate(_, id)) = heap.pop() {
        if nodes >= max_nodes {
            break;
        }
        let (j, sj) = (index[id], scaling[id]);
        for p in colptr[j]..colptr[j + 1] {
            let i = rowidx[p];
            if i == j {
                continue;
            }
            let aii = diag(i);
            let child_scaling = -vals[p] * sj / aii;
            let amount = aii * child_scaling;
            let res = total_of(i)? * amount;
            checksum += res;
            nodes += 1;
            scaling.push(child_scaling);
            index.push(i);
            heap.push(Candidate(res.abs(), index.len() - 1));
            if nodes >= max_nodes {
                break;
            }
        }
    }
    Ok((checksum, nodes))
}
