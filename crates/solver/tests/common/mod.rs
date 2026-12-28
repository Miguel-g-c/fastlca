//! Shared by the test files: the solvers under test, by name, and the accuracy every
//! solve must reach.
#![allow(dead_code)]

use fastlca_solver::{Csc, Error, Factorization, Options, Precision, Symbolic};
use fastlca_test_matrices as test_matrices;
use rand::rngs::StdRng;
use rand::{RngExt as _, SeedableRng};

/// "fastlca-f64": f64 factors. "fastlca-mixed": f32 factors refined in f64. "fastlca-f32":
/// f32 factors alone. "-nocheck": without the check on solves.
pub fn opts(name: &str) -> Options {
    let (base, check) = match name.strip_suffix("-nocheck") {
        Some(base) => (base, false),
        None => (name, true),
    };
    let precision = match base {
        "fastlca-f64" => Precision::F64,
        "fastlca-mixed" => Precision::Mixed,
        "fastlca-f32" => Precision::F32,
        _ => panic!("unknown solver {name}"),
    };
    Options::new(precision).check(check)
}

/// The factorization of `a` by the solver `name`.
pub fn factor(name: &str, a: &Csc) -> Factorization {
    factor_with(&opts(name), a)
}

pub fn factor_with(opts: &Options, a: &Csc) -> Factorization {
    Symbolic::new(a, opts)
        .and_then(|sym| sym.factor(a))
        .unwrap_or_else(|why| panic!("{opts:?}: {why}"))
}

/// `solve` or `solve_transposed`.
pub fn solve(lu: &Factorization, b: &mut [f64], transpose: bool) -> Result<(), Error> {
    if transpose { lu.solve_transposed(b) } else { lu.solve(b) }
}

/// An ecoinvent-like matrix: a long acyclic supply chain around a cyclic core.
pub fn eco(n: usize, seed: u64) -> Csc {
    test_matrices::eco(n, seed, &test_matrices::EcoParams::default())
}

/// `a` with rows 0 and 1 swapped: columns 0 and 1 lose their diagonal entry, so GMRES
/// cannot take it, and every first one-shot solve of it, or of new values on its pattern,
/// declines and factorizes.
pub fn rows_swapped(a: &Csc) -> Csc {
    let mut t = Vec::with_capacity(a.nnz());
    for j in 0..a.n() {
        for p in a.colptr()[j]..a.colptr()[j + 1] {
            let i = match a.rowidx()[p] {
                0 => 1,
                1 => 0,
                i => i,
            };
            t.push((i, j, a.values()[p]));
        }
    }
    Csc::from_triplets(a.n(), t)
}

/// Normwise backward error of x as a solution of A x = b (or Aᵀ x = b).
pub fn backward_error(a: &Csc, x: &[f64], b: &[f64], transpose: bool) -> f64 {
    let mut r = vec![0f64; a.n()];
    if transpose {
        a.matvec_transposed(x, &mut r)
    } else {
        a.matvec(x, &mut r)
    }
    let rn = r.iter().zip(b).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
    let xn = x.iter().fold(0f64, |s, v| s.max(v.abs()));
    let bn = b.iter().fold(0f64, |s, v| s.max(v.abs()));
    let an = if transpose {
        test_matrices::norm_inf(&a.transpose())
    } else {
        test_matrices::norm_inf(a)
    };
    rn / (an * xn + bn)
}

/// The largest componentwise backward error (`Csc::componentwise_backward_error`) of the
/// k columns of `x` as solutions of A X = B (or Aᵀ X = B).
pub fn worst_backward_error(a: &Csc, x: &[f64], b: &[f64], k: usize, transpose: bool) -> f64 {
    let n = a.n();
    let mut residual = vec![0f64; n];
    (0..k)
        .map(|c| {
            a.componentwise_backward_error(
                &x[c * n..(c + 1) * n],
                &b[c * n..(c + 1) * n],
                &mut residual,
                transpose,
            )
        })
        .fold(0f64, f64::max)
}

/// A factorization answers A x = b and Aᵀ x = b to machine precision, for a block of
/// right-hand sides and for one.
pub fn check(lu: &Factorization, a: &Csc, label: &str) {
    let n = a.n();
    let mut rng = StdRng::seed_from_u64(1);
    let k = 7;
    let b: Vec<f64> = (0..n * k).map(|_| rng.random_range(-1.0..1.0)).collect();
    for transpose in [false, true] {
        let mut x = b.clone();
        solve(lu, &mut x, transpose)
            .unwrap_or_else(|why| panic!("{label} transpose={transpose}: {why}"));
        for c in 0..k {
            let e = backward_error(a, &x[c * n..(c + 1) * n], &b[c * n..(c + 1) * n], transpose);
            assert!(e < 1e-13, "{label} transpose={transpose} rhs {c}: backward error {e:e}");
        }
        // single right-hand side: backward stable too, and (for f64 factors, which
        // take identical operations) the same answer as the block solve. Mixed
        // precision stops refining at a backward-error target, so on these badly
        // scaled matrices two solves agree only to cond(A)·1e-15.
        let mut x1 = b[..n].to_vec();
        solve(lu, &mut x1, transpose)
            .unwrap_or_else(|why| panic!("{label} transpose={transpose}, single rhs: {why}"));
        let e1 = backward_error(a, &x1, &b[..n], transpose);
        assert!(e1 < 1e-13, "{label} single rhs: backward error {e1:e}");
        if label.contains("mixed") || label.contains("f32") {
            continue;
        }
        let diff = x1.iter().zip(&x[..n]).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
        let xn = x1.iter().fold(0f64, |m, v| m.max(v.abs()));
        assert!(diff <= 1e-10 * xn, "{label}: single vs block solve differ by {diff:e}");
    }
}

/// Largest relative difference over the entries that matter (above 1e-8 of the largest).
pub fn rel_diff(x: &[f64], reference: &[f64]) -> f64 {
    let top = reference.iter().fold(0f64, |a, v| a.max(v.abs()));
    x.iter()
        .zip(reference)
        .filter(|(_, r)| r.abs() > 1e-8 * top)
        .map(|(a, r)| (a - r).abs() / r.abs())
        .fold(0.0, f64::max)
}

/// A⁻¹ b, or A⁻ᵀ b, by the factorization in f64.
pub fn lu_solution(a: &Csc, b: &[f64], transpose: bool) -> Vec<f64> {
    let mut x = b.to_vec();
    solve(&factor("fastlca-f64", a), &mut x, transpose).unwrap();
    x
}

/// Every `every`-th row of `a` multiplied by `factor`, and the factor of each row.
pub fn scaled_rows(a: &Csc, every: usize, factor: f64) -> (Csc, Vec<f64>) {
    let mut m = a.clone();
    let d: Vec<f64> = (0..a.n()).map(|i| if i % every == 0 { factor } else { 1.0 }).collect();
    for (p, &i) in a.rowidx().iter().enumerate() {
        m.values_mut()[p] *= d[i];
    }
    (m, d)
}

/// Rows in another order than columns: the solver aligns them first.
pub fn permuted_rows(a: &Csc, shift: usize) -> Csc {
    let n = a.n();
    let t: Vec<(usize, usize, f64)> = (0..n)
        .flat_map(|j| (a.colptr()[j]..a.colptr()[j + 1]).map(move |p| (p, j)))
        .map(|(p, j)| ((a.rowidx()[p] * 7 + shift) % n, j, a.values()[p]))
        .collect();
    Csc::from_triplets(n, t)
}

/// An irreducible block whose diagonal is too weak for diagonal pivots, optionally next to a
/// healthy block. Every solve that reaches it needs a rescue (the factorization after a
/// matching of the rows), and in mixed precision the refinement of its f32 factors stalls
/// first, which makes its f64 factors on first need.
pub fn weak_block(n: usize, healthy: usize) -> Csc {
    // random entries in (0, 1), ones on the cycle below the diagonal, 1e-7 on the
    // diagonal; and a separate healthy block (unit diagonal)
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut e: std::collections::BTreeMap<(usize, usize), f64> = std::collections::BTreeMap::new();
    for j in 0..n {
        for _ in 0..6 {
            let i = (rnd() % n as u64) as usize;
            e.insert((j, i), (rnd() % 1_000_000) as f64 / 1e6 + 1e-3);
        }
        e.insert((j, (j + 1) % n), 1.0);
    }
    for j in 0..n {
        e.insert((j, j), 1e-7);
    }
    for j in 0..healthy {
        let g = n + j;
        e.insert((g, g), 1.0);
        e.insert((g, n + (j + 1) % healthy), -0.3);
        e.insert((g, n + (j + 5) % healthy), -0.2);
    }
    Csc::from_triplets(n + healthy, e.into_iter().map(|((j, i), v)| (i, j, v)).collect())
}

/// Every off-diagonal value of `a` multiplied by 1 + `rel` · u, u uniform in [-1, 1].
pub fn moved(a: &Csc, rel: f64, state: &mut u64) -> Csc {
    let mut b = a.clone();
    for j in 0..a.n() {
        for p in b.colptr()[j]..b.colptr()[j + 1] {
            if b.rowidx()[p] != j {
                *state ^= *state << 13;
                *state ^= *state >> 7;
                *state ^= *state << 17;
                b.values_mut()[p] *=
                    1.0 + rel * (2.0 * ((*state >> 11) as f64 / (1u64 << 53) as f64) - 1.0);
            }
        }
    }
    b
}

/// x = A⁻¹ b by the factors of A, the starting point of the perturbed solves.
pub fn first_guess(s: &Factorization, b: &[f64]) -> Vec<f64> {
    let mut x = b.to_vec();
    s.solve(&mut x).unwrap();
    x
}
