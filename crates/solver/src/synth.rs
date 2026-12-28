// Synthetic technology matrices, for the solver's unit tests and for `fastlca-test-matrices`.
// Both include this file (the solver under `#[cfg(test)]`, `fastlca-test-matrices` with
// `include!`), so they make the same matrices bit for bit. The includer imports `Csc`.
//
// `eco` has the shape of a large process database, A = I - Z (after unit scaling):
//   * ~12 non-zeros per column on average, heavy-tailed (log-normal) column counts,
//   * hub rows (electricity / transport / heat markets) supplying a large share
//     of inputs, with heavy-tailed (Pareto) row popularity overall,
//   * a large strongly connected core where every direction of supply is allowed,
//   * the rest nearly triangular: downstream processes draw from the core, the
//     hubs and earlier processes, with a small share of short backward links,
//   * rows and columns scaled across orders of magnitude (kg, MJ, kWh, units,
//     unit processes with odd reference amounts) and ~3% negative reference
//     products (waste treatment), so pivoting has real work to do,
//   * a final random symmetric permutation, like database ordering.
//
// `dense`: uniform random 1% density, same value model.

use rand::rngs::StdRng;
use rand::{RngExt as _, SeedableRng};
use rand_distr::{Distribution, LogNormal};
use std::collections::HashSet;

pub struct EcoParams {
    pub core_frac: f64,
    pub hub_frac: f64,
    pub mean_offdiag: f64,
    pub p_backward: f64,
}

impl Default for EcoParams {
    fn default() -> Self {
        EcoParams { core_frac: 0.40, hub_frac: 0.005, mean_offdiag: 11.0, p_backward: 0.02 }
    }
}

/// Weighted sampler over a contiguous index range with prefix sampling support.
struct Cum {
    offset: usize,
    cum: Vec<f64>,
}

impl Cum {
    fn new(offset: usize, w: &[f64]) -> Self {
        let mut cum = Vec::with_capacity(w.len());
        let mut s = 0.0;
        for &x in w {
            s += x;
            cum.push(s);
        }
        Cum { offset, cum }
    }
    fn len(&self) -> usize {
        self.cum.len()
    }
    /// Sample among the first `upto` entries (positions 0..upto).
    fn sample_prefix(&self, rng: &mut StdRng, upto: usize) -> usize {
        let total = self.cum[upto - 1];
        let u = rng.random::<f64>() * total;
        let pos = self.cum[..upto].partition_point(|&c| c <= u).min(upto - 1);
        self.offset + pos
    }
    fn sample(&self, rng: &mut StdRng) -> usize {
        self.sample_prefix(rng, self.len())
    }
}

fn pareto_weight(rng: &mut StdRng, alpha: f64) -> f64 {
    let u: f64 = rng.random::<f64>();
    (1.0 - u).powf(-1.0 / alpha).min(1e4)
}

/// Turns an I - Z structure (off-diagonal entries with weights) into scaled values.
fn finish(n: usize, cols: Vec<Vec<(usize, f64)>>, rng: &mut StdRng, permute: bool) -> Csc {
    let unit = LogNormal::new(0.0, 2.0).unwrap();
    let r: Vec<f64> = (0..n).map(|_| unit.sample(rng)).collect();
    let s: Vec<f64> = (0..n)
        .map(|_| {
            let v = unit.sample(rng);
            if rng.random::<f64>() < 0.03 { -v } else { v }
        })
        .collect();
    let perm: Vec<usize> = if permute {
        let mut p: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let k = rng.random_range(0..=i);
            p.swap(i, k);
        }
        p
    } else {
        (0..n).collect()
    };
    let mut t = Vec::with_capacity(cols.iter().map(|c| c.len() + 1).sum());
    for (j, col) in cols.into_iter().enumerate() {
        // column sum of Z below 1 keeps I - Z non-singular (spectral radius < 1)
        let target: f64 = rng.random_range(0.2..0.95);
        let total: f64 = col.iter().map(|&(_, w)| w).sum();
        t.push((perm[j], perm[j], r[j] * s[j]));
        for (i, w) in col {
            let z = target * w / total;
            t.push((perm[i], perm[j], -z * r[i] * s[j]));
        }
    }
    Csc::from_triplets(n, t)
}

pub fn eco(n: usize, seed: u64, p: &EcoParams) -> Csc {
    let mut rng = StdRng::seed_from_u64(seed);
    let n_core = ((n as f64) * p.core_frac) as usize;
    let n_hub = (((n as f64) * p.hub_frac) as usize).max(8);
    // Index layout before permutation: [hubs | core | downstream in topological order]
    let hub_w: Vec<f64> = (0..n_hub).map(|k| 1.0 / (k as f64 + 1.0).powf(0.8)).collect();
    let core_w: Vec<f64> = (n_hub..n_core).map(|_| pareto_weight(&mut rng, 1.3)).collect();
    let down_w: Vec<f64> = (n_core..n).map(|_| pareto_weight(&mut rng, 1.3)).collect();
    let hubs = Cum::new(0, &hub_w);
    let core = Cum::new(n_hub, &core_w);
    let down = Cum::new(n_core, &down_w);

    let sigma: f64 = 0.9;
    let mu = p.mean_offdiag.ln() - sigma * sigma / 2.0;
    let kdist = LogNormal::new(mu, sigma).unwrap();
    let wdist = LogNormal::new(0.0, 1.5).unwrap();
    let kmax = (n / 20).max(20);

    let mut cols = Vec::with_capacity(n);
    for j in 0..n {
        let k = (kdist.sample(&mut rng).round() as usize).clamp(1, kmax);
        let mut seen = HashSet::with_capacity(k * 2);
        let mut col = Vec::with_capacity(k);
        let mut tries = 0;
        while col.len() < k && tries < 20 * k {
            tries += 1;
            let u: f64 = rng.random::<f64>();
            let i = if j < n_core {
                if u < 0.35 { hubs.sample(&mut rng) } else { core.sample(&mut rng) }
            } else {
                let t = j - n_core;
                if u < 0.30 {
                    hubs.sample(&mut rng)
                } else if u < 0.55 || t == 0 {
                    core.sample(&mut rng)
                } else if u < 1.0 - p.p_backward {
                    down.sample_prefix(&mut rng, t)
                } else {
                    // short backward link: a later downstream process feeds this one
                    let hi = (t + 50).min(down.len() - 1);
                    if hi <= t { continue; }
                    n_core + rng.random_range(t + 1..=hi)
                }
            };
            if i == j || !seen.insert(i) {
                continue;
            }
            col.push((i, wdist.sample(&mut rng)));
        }
        cols.push(col);
    }
    finish(n, cols, &mut rng, true)
}

pub fn dense(n: usize, density: f64, seed: u64) -> Csc {
    let mut rng = StdRng::seed_from_u64(seed);
    let k = ((n as f64 * density).round() as usize).saturating_sub(1).max(1);
    let wdist = LogNormal::new(0.0, 1.5).unwrap();
    let mut cols = Vec::with_capacity(n);
    for j in 0..n {
        let mut seen = HashSet::with_capacity(k * 2);
        let mut col = Vec::with_capacity(k);
        while col.len() < k {
            let i = rng.random_range(0..n);
            if i == j || !seen.insert(i) {
                continue;
            }
            col.push((i, wdist.sample(&mut rng)));
        }
        cols.push(col);
    }
    finish(n, cols, &mut rng, false)
}
