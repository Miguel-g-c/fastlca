//! Every configuration solves A x = b and Aᵀ y = c to backward error ~ machine precision
//! on the synthetic profiles: one and many right-hand sides, new values on the same
//! pattern, a cached analysis, a parallel factorization, sparse and near-dense blocks.

mod common;

use common::{backward_error, check, eco, factor, factor_with, opts, solve};
use fastlca_solver::{Cache, Csc, Factorization};
use fastlca_test_matrices as test_matrices;
use rand::rngs::StdRng;
use rand::{RngExt as _, SeedableRng};

const SOLVERS: [&str; 2] = ["fastlca-f64", "fastlca-mixed"];

/// The same pattern with every value scaled by a random factor in `range`.
fn perturbed(a: &Csc, range: std::ops::Range<f64>, rng: &mut StdRng) -> Csc {
    let mut b = a.clone();
    b.values_mut().iter_mut().for_each(|v| *v *= rng.random_range(range.clone()));
    b
}

#[test]
fn accurate_on_every_profile() {
    for (name, a) in [
        ("eco_800", eco(800, 11)),
        ("eco_3000", eco(3000, 12)),
        ("dense_300", test_matrices::dense(300, 0.05, 13)),
    ] {
        for sv in SOLVERS {
            check(&factor(sv, &a), &a, &format!("{sv} on {name}"));
        }
    }
}

#[test]
fn refactor_with_new_values() {
    let a = eco(3000, 21);
    let b = perturbed(&a, 0.7..1.3, &mut StdRng::seed_from_u64(2));
    for sv in SOLVERS {
        let mut lu = factor(sv, &a);
        lu.refactor(&b).unwrap();
        check(&lu, &b, &format!("{sv} refactor"));
        // and from the values alone
        lu.refactor_values(a.values()).unwrap();
        check(&lu, &a, &format!("{sv} refactor_values"));
    }
}

/// The second matrix with a sparsity pattern takes its analysis from the cache (the same
/// one: a pointer), and the two factorizations are independent.
#[test]
fn cached_analysis_factors_new_values() {
    let a = eco(3000, 41);
    let b = perturbed(&a, 0.7..1.3, &mut StdRng::seed_from_u64(3));
    let cache = Cache::new();
    for sv in SOLVERS {
        let (sym1, _) = cache.analyze(&a, &opts(sv)).unwrap();
        let lu1 = sym1.factor(&a).unwrap();
        let (sym2, hit) = cache.analyze(&b, &opts(sv)).unwrap();
        assert!(hit, "{sv}: same pattern, no cache hit");
        assert!(sym2.ptr_eq(&sym1), "{sv}: a hit is the kept analysis, not a copy");
        let lu2 = sym2.factor(&b).unwrap();
        check(&lu2, &b, &format!("{sv} cached"));
        check(&lu1, &a, &format!("{sv} first"));
    }
}

#[test]
fn parallel_factorization_matches() {
    let a = eco(3000, 31);
    for sv in SOLVERS {
        check(&factor_with(&opts(sv).threads(4), &a), &a, &format!("{sv} threads=4"));
    }
}

/// The f32 factors of one matrix precondition GMRES for nearby matrices: no new
/// factorization per draw.
#[test]
fn perturbed_gmres_batch_converges() {
    let a = eco(3000, 41);
    let n = a.n();
    let pre = factor("fastlca-f32", &a);
    let mut rng = StdRng::seed_from_u64(3);
    let mats: Vec<Csc> = (0..8).map(|_| perturbed(&a, 0.9..1.1, &mut rng)).collect();
    let mut rhs = vec![0f64; n];
    rhs[n / 3] = 1.0;
    let mut xs = vec![vec![0f64; n]; mats.len()];
    let (_, ok) = pre.solve_perturbed_batch(&mats, &rhs, &mut xs, 1e-14, 80).unwrap();
    for (d, m) in mats.iter().enumerate() {
        assert!(ok[d], "draw {d} did not converge");
        let e = backward_error(m, &xs[d], &rhs, false);
        assert!(e < 1e-13, "draw {d}: backward error {e:e}");
    }
}

/// The triangular part of an ecoinvent-like matrix becomes 1×1 blocks: the blocks are the
/// strongly connected components of the supply graph.
#[test]
fn btf_blocks_cover_scc_structure() {
    let a = eco(3000, 51);
    let (largest, count) = test_matrices::scc(&a);
    let info = factor("fastlca-f64", &a).info();
    assert!(info.contains(&format!("btf_blocks={count}")), "{info}");
    assert!(info.contains(&format!("max_block={largest}")), "{info}");
}

/// Solves the unit right-hand sides of `columns` in one block and checks each against
/// its unit vector.
fn check_inverse_columns(
    lu: &Factorization,
    a: &Csc,
    columns: &[usize],
    transpose: bool,
    label: &str,
) {
    let (n, k) = (a.n(), columns.len());
    let mut x = vec![0f64; n * k];
    for (t, &c) in columns.iter().enumerate() {
        x[t * n + c] = 1.0;
    }
    solve(lu, &mut x, transpose)
        .unwrap_or_else(|why| panic!("{label} transpose={transpose}: {why}"));
    for (t, &c) in columns.iter().enumerate() {
        let mut e = vec![0f64; n];
        e[c] = 1.0;
        let be = backward_error(a, &x[t * n..(t + 1) * n], &e, transpose);
        assert!(be < 1e-13, "{label} transpose={transpose} col {c}: backward error {be:e}");
    }
}

/// Columns of A⁻¹ and A⁻ᵀ through block solves of unit right-hand sides (sparse RHS:
/// most supernodes start at zero and are skipped), in the solver's preferred order.
#[test]
fn unit_rhs_blocks_give_inverse_columns() {
    let a = eco(3000, 51);
    let n = a.n();
    for sv in SOLVERS {
        let lu = factor(sv, &a);
        let order = lu.column_order().unwrap();
        let mut seen = vec![false; n];
        order.iter().for_each(|&c| seen[c] = true);
        assert!(
            order.len() == n && seen.iter().all(|&v| v),
            "{sv}: the order is not a permutation of the columns"
        );
        for transpose in [false, true] {
            for chunk in [&order[..40], &order[1500..1600], &order[n - 33..]] {
                check_inverse_columns(&lu, &a, chunk, transpose, sv);
            }
        }
    }
}

/// A near-dense block (an input-output table) skips the ordering and is factored as one
/// dense front: accurate for single and block solves, both directions, sequential and
/// threaded (the block is large enough for the threaded products of the mixed-precision
/// refinement), for inverse columns taken in elimination order (forward solves that start
/// at the first non-zero row), and after new values.
#[test]
fn near_dense_block_is_one_dense_front() {
    let a = test_matrices::dense(1600, 0.9, 61);
    let n = a.n();
    assert!(a.nnz() > 1 << 21);
    let mut rng = StdRng::seed_from_u64(3);
    for sv in SOLVERS {
        for threads in [1, 4] {
            let label = format!("{sv} x{threads}");
            let mut lu = factor_with(&opts(sv).threads(threads), &a);
            assert!(lu.info().contains("dense_front"), "{label}: {}", lu.info());
            check(&lu, &a, &label);
            let order = lu.column_order().unwrap();
            for transpose in [false, true] {
                for chunk in [&order[..40], &order[700..764], &order[n - 33..]] {
                    check_inverse_columns(&lu, &a, chunk, transpose, &label);
                }
            }
            let a2 = perturbed(&a, 0.9..1.1, &mut rng);
            lu.refactor(&a2).unwrap();
            check(&lu, &a2, &format!("{label} refactored"));
        }
    }
}

/// A dense block of any size that takes the multifrontal path, from 64 rows up (a small
/// input-output table), is one dense front too, and accurate: single and block solves, both
/// directions, sequential and threaded.
#[test]
fn small_dense_block_is_one_dense_front() {
    for (n, fill, seed) in [(64, 0.5, 64), (300, 0.3, 65), (511, 0.6, 66)] {
        let a = test_matrices::dense(n, fill, seed);
        for sv in SOLVERS {
            for threads in [1, 4] {
                let label = format!("{sv} x{threads} on dense({n}, {fill})");
                let lu = factor_with(&opts(sv).threads(threads), &a);
                assert!(lu.info().contains("dense_front"), "{label}: {}", lu.info());
                check(&lu, &a, &label);
            }
        }
    }
}

/// A block whose factors fill completely but which is itself sparse keeps the ordering
/// and the symbolic factorization: the density test must not fire on it.
#[test]
fn sparse_block_keeps_its_ordering() {
    for a in
        [test_matrices::dense(800, 0.05, 62), test_matrices::dense(300, 0.05, 62), eco(3000, 63)]
    {
        let info = factor("fastlca-f64", &a).info();
        assert!(!info.contains("dense_front"), "{info}");
    }
}

/// One loop of 200 rows: a dense core of 120 and a tail of 80 vertices with one neighbor
/// on each side. 36% full, but 40% of its vertices are sparse enough for AMD to order.
fn dense_core_with_sparse_tail() -> Csc {
    let (core, m) = (120, 200);
    let mut t = Vec::new();
    for j in 0..m {
        let next = (j + 1) % m;
        t.push((j, j, 1.0));
        t.push((next, j, -0.3));
        if j < core {
            t.extend(
                (0..core).filter(|&i| i != j && i != next).map(|i| (i, j, -0.5 / core as f64)),
            );
        }
    }
    Csc::from_triplets(m, t)
}

/// The density test is more than the fill: a block at least 25% full whose vertices are
/// not all dense for AMD keeps the ordering (and is accurate), and a dense block below
/// the multifrontal path (63 rows) is never a dense front.
#[test]
fn full_enough_blocks_the_density_test_rejects() {
    let tail = dense_core_with_sparse_tail();
    assert!(tail.nnz() * 4 >= tail.n() * tail.n(), "{} entries", tail.nnz());
    for (name, a) in [
        ("dense core with a sparse tail", tail),
        ("dense(63, 0.5)", test_matrices::dense(63, 0.5, 67)),
    ] {
        for sv in SOLVERS {
            let lu = factor(sv, &a);
            assert!(!lu.info().contains("dense_front"), "{sv} on {name}: {}", lu.info());
            check(&lu, &a, &format!("{sv} on {name}"));
        }
    }
}
