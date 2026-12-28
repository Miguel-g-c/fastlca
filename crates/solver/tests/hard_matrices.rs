//! No wrong answer comes back as a solution, and the answer does not depend on the order of the
//! rows or on the units: matrices with weak diagonals, rows in another order, values over many
//! decades, dense blocks.

mod common;

use common::{
    eco, factor, lu_solution, moved, opts, permuted_rows, rel_diff, scaled_rows, solve, weak_block,
};
use fastlca_solver::{Cache, Csc, Error, SolvedBy, Symbolic};

/// The factorization-free path must never return a wrong solution as converged, on a
/// matrix whose rows are in very different units (‖A‖∞ huge), over perturbed draws.
#[test]
fn one_shot_solves_match_lu_on_badly_scaled_draws() {
    let (a, _) = scaled_rows(&eco(3000, 71), 13, 1e11);
    let n = a.n();
    let cache = Cache::new();
    for d in 0..40u64 {
        let mut m = a.clone();
        for (k, v) in m.values_mut().iter_mut().enumerate() {
            let z = ((k as u64).wrapping_mul(2654435761).wrapping_add(d * 7919) % 2001) as f64
                / 1000.0
                - 1.0;
            *v *= (0.6 * z).exp();
        }
        let mut b = vec![0f64; n];
        b[(d as usize * 97) % n] = 1.0;
        let reference = lu_solution(&m, &b, false);
        let mut x = b.clone();
        let via = cache.solve_once(&m, &mut x, &opts("fastlca-f64"), false).unwrap();
        let e = rel_diff(&x, &reference);
        assert!(e < 1e-9, "draw {d} via {via:?}: relative difference to LU {e:e}");
    }
}

/// A non-finite matrix gives no converged iterate: the solve refuses it.
#[test]
fn gmres_reports_non_finite_as_failure() {
    let mut a = eco(400, 72);
    let p = a.colptr()[5];
    a.values_mut()[p] = f64::NAN;
    let mut plan = fastlca_solver::iterative::GmresPlan::new(
        &a,
        false,
        fastlca_solver::iterative::Preconditioner::Jacobi,
    )
    .unwrap();
    let b = vec![1f64; a.n()];
    let mut x = vec![0f64; a.n()];
    let st = plan.solve(&a, &b, &mut x, 1e-14, 30, 100);
    assert!(matches!(st, Err(Error::NonFiniteMatrix)), "{st:?}");
}

/// Rows in another order than columns (a caller that numbers products and activities
/// apart): same solution as the aligned system, forward and transposed.
#[test]
fn rows_not_aligned_with_columns_give_the_same_solution() {
    let a = eco(3000, 73);
    let n = a.n();
    let m = permuted_rows(&a, 11);
    let b: Vec<f64> = (0..n).map(|i| if i % 37 == 0 { 1.0 } else { 0.0 }).collect();
    let pb: Vec<f64> = {
        let mut t = vec![0f64; n];
        for i in 0..n {
            t[(i * 7 + 11) % n] = b[i];
        }
        t
    };
    let x0 = lu_solution(&a, &b, false);
    for name in ["fastlca-f64", "fastlca-mixed"] {
        let s = factor(name, &m);
        let mut x = pb.clone();
        solve(&s, &mut x, false).unwrap_or_else(|why| panic!("{name}: {why}"));
        assert!(rel_diff(&x, &x0) < 1e-10, "{name}: {:e}", rel_diff(&x, &x0));
        // Aᵀ y = c with A = Pᵀ M: y = Pᵀ z, z = M⁻ᵀ c
        let c: Vec<f64> = (0..n).map(|i| 1.0 + (i % 5) as f64).collect();
        let y0 = lu_solution(&a, &c, true);
        let mut z = c.clone();
        s.solve_transposed(&mut z).unwrap();
        let y: Vec<f64> = (0..n).map(|i| z[(i * 7 + 11) % n]).collect();
        assert!(rel_diff(&y, &y0) < 1e-10, "{name} transposed: {:e}", rel_diff(&y, &y0));
    }
}

/// A change of unit of some products (row scaling) does not change the solution.
#[test]
fn row_scaling_keeps_the_solution() {
    let a = eco(3000, 74);
    let n = a.n();
    let b: Vec<f64> = (0..n).map(|i| if i == n / 2 { 1.0 } else { 0.0 }).collect();
    let x0 = lu_solution(&a, &b, false);
    for scale in [1e-12, 1e-6, 1e9, 1e12] {
        let (m, d) = scaled_rows(&a, 20, scale);
        let rhs: Vec<f64> = b.iter().zip(&d).map(|(v, s)| v * s).collect();
        for name in ["fastlca-f64", "fastlca-mixed"] {
            let s = factor(name, &m);
            let mut x = rhs.clone();
            solve(&s, &mut x, false).unwrap_or_else(|why| panic!("{name} ×{scale:e}: {why}"));
            assert!(rel_diff(&x, &x0) < 1e-9, "{name} rows ×{scale:e}: {:e}", rel_diff(&x, &x0));
        }
    }
}

/// Small diagonals in a well-conditioned system (no dominant diagonal).
#[test]
fn small_diagonals_are_solved_accurately() {
    for eps in [1e-6, 1e-10, 1e-12, 1e-14, 0.0] {
        // [[eps, 1], [1, 1]] x = [1, 2]
        let mut t = vec![(1usize, 0usize, 1.0), (0, 1, 1.0), (1, 1, 1.0)];
        if eps != 0.0 {
            t.push((0, 0, eps));
        }
        let a = Csc::from_triplets(2, t);
        let exact = [1.0 / (1.0 - eps), (1.0 - 2.0 * eps) / (1.0 - eps)];
        for name in ["fastlca-f64", "fastlca-mixed"] {
            let s = factor(name, &a);
            let mut x = vec![1.0, 2.0];
            solve(&s, &mut x, false).unwrap_or_else(|why| panic!("{name} eps {eps:e}: {why}"));
            assert!(
                (x[0] - exact[0]).abs() < 1e-12 && (x[1] - exact[1]).abs() < 1e-12,
                "{name} eps {eps:e}: {x:?}"
            );
        }
    }
    // a cyclic block of 500 with 1e-7 on the diagonal and ones on the sub-diagonal cycle
    let n = 500;
    let mut t = Vec::new();
    for j in 0..n {
        t.push((j, j, 1e-7));
        t.push(((j + 1) % n, j, 1.0));
        t.push(((j + 7) % n, j, 0.25));
    }
    let a = Csc::from_triplets(n, t);
    let xt: Vec<f64> = (0..n).map(|i| 1.0 + (i % 3) as f64).collect();
    let mut b = vec![0f64; n];
    a.matvec(&xt, &mut b);
    for name in ["fastlca-f64", "fastlca-mixed"] {
        let s = factor(name, &a);
        let mut x = b.clone();
        solve(&s, &mut x, false).unwrap_or_else(|why| panic!("{name}: {why}"));
        assert!(rel_diff(&x, &xt) < 1e-9, "{name}: {:e}", rel_diff(&x, &xt));
    }
}

/// Singular matrices and non-finite input are reported, without a panic and without
/// NaN or Inf passed off as a solution.
#[test]
fn singular_and_non_finite_are_errors() {
    let base = eco(300, 75);
    // a zero on the diagonal of a process outside any cycle, a singular 2-cycle, a NaN entry
    let mut zero_diag =
        Csc::from_triplets(3, vec![(0, 0, 1.0), (1, 1, 0.0), (2, 2, 1.0), (0, 1, -0.5)]);
    zero_diag.values_mut().iter_mut().for_each(|v| *v += 0.0);
    let singular_loop = Csc::from_triplets(
        3,
        vec![(0, 0, 1.0), (1, 0, -1.0), (0, 1, -1.0), (1, 1, 1.0), (2, 2, 1.0)],
    );
    let mut nan = base.clone();
    nan.values_mut()[3] = f64::NAN;
    let cache = Cache::new();
    for (label, a) in
        [("zero diagonal", &zero_diag), ("singular loop", &singular_loop), ("NaN entry", &nan)]
    {
        let expected = |e: &Error| {
            if label == "NaN entry" {
                matches!(e, Error::NonFiniteMatrix)
            } else {
                matches!(e, Error::Singular(_))
            }
        };
        for name in ["fastlca-f64", "fastlca-mixed"] {
            match Symbolic::new(a, &opts(name)).unwrap().factor(a) {
                Err(e) => assert!(expected(&e), "{label} {name}: {e:?}"),
                Ok(_) => panic!("{label} {name}: factorized"),
            }
        }
        let mut x = vec![1f64; a.n()];
        match cache.solve_once(a, &mut x, &opts("fastlca-f64"), false) {
            Err(e) => assert!(expected(&e), "{label}: solve_once: {e:?}"),
            Ok(via) => panic!("{label}: solve_once reported no error ({via:?}), x = {:?}", &x[..3]),
        }
        assert!(x.iter().all(|v| v.is_nan()), "{label}: solve_once left {:?}", &x[..3]);
    }
    // NaN in the demand
    let s = factor("fastlca-mixed", &base);
    let mut b = vec![0f64; base.n()];
    b[1] = f64::NAN;
    assert!(
        matches!(s.solve(&mut b), Err(Error::NonFiniteRhs { column: 0, .. }))
            && b.iter().all(|v| v.is_nan())
    );
    // and the factorization still works for the next, finite, demand
    let mut b = vec![0f64; base.n()];
    b[1] = 1.0;
    let mut x = b.clone();
    s.solve(&mut x).unwrap();
    assert!(x.iter().all(|v| v.is_finite()));
    // zero demand: zero supply, on every path
    let mut z = vec![0f64; base.n()];
    assert_eq!(
        cache.solve_once(&base, &mut z, &opts("fastlca-f64"), false).unwrap(),
        SolvedBy::ZeroRhs
    );
    assert!(z.iter().all(|&v| v == 0.0));
}

/// Mixed precision with a batch of right-hand sides is as accurate as with one.
#[test]
fn a_mixed_precision_batch_is_as_accurate_as_one_right_hand_side() {
    let a = eco(3000, 77);
    let n = a.n();
    let k = 12;
    let mut b = vec![0f64; n * k];
    for c in 0..k {
        b[c * n + (c * 211 + 5) % n] = 1.0;
    }
    let f64s = factor("fastlca-f64", &a);
    let mixed = factor("fastlca-mixed", &a);
    let mut x64 = b.clone();
    f64s.solve(&mut x64).unwrap();
    let mut x32 = b.clone();
    mixed.solve(&mut x32).unwrap();
    for c in 0..k {
        let (p, q) = (&x32[c * n..(c + 1) * n], &x64[c * n..(c + 1) * n]);
        // every non-zero entry, however small
        let worst = p
            .iter()
            .zip(q)
            .filter(|(_, r)| **r != 0.0)
            .map(|(a, r)| (a - r).abs() / r.abs())
            .fold(0.0, f64::max);
        assert!(worst < 1e-9, "column {c}: {worst:e}");
    }
}

/// Every column of a batch is right, for every batch size, on a matrix whose
/// factorization needs the rescue path, with the healthy functional units first.
#[test]
fn every_column_of_every_batch_size_is_right() {
    for (label, a, first) in
        [("weak block", weak_block(300, 0), 0usize), ("healthy + weak", weak_block(300, 200), 300)]
    {
        let n = a.n();
        for name in ["fastlca-f64", "fastlca-mixed"] {
            for k in 1..=64usize {
                // a fresh factorization per batch size, as a new calculation would have
                let s = factor(name, &a);
                // true solutions with a few non-zeros; the first columns sit in the healthy part
                let mut xt = vec![0f64; n * k];
                for c in 0..k {
                    let base = if c % 16 == 0 || c + 1 == k { first } else { 0 };
                    let span = if base == 0 && first > 0 { first } else { n - base };
                    for q in 0..5 {
                        xt[c * n + base + (c * 37 + q * 53) % span] = 1.0 + q as f64;
                    }
                }
                let mut b = vec![0f64; n * k];
                for c in 0..k {
                    a.matvec(&xt[c * n..(c + 1) * n], &mut b[c * n..(c + 1) * n]);
                }
                let mut x = b.clone();
                solve(&s, &mut x, false)
                    .unwrap_or_else(|why| panic!("{label} {name} k={k}: {why}"));
                for c in 0..k {
                    let e = rel_diff(&x[c * n..(c + 1) * n], &xt[c * n..(c + 1) * n]);
                    assert!(
                        e < 1e-8,
                        "{label} {name}: batch of {k}, column {c}: relative error {e:e}"
                    );
                }
            }
        }
    }
}

/// Batches on a technology matrix whose product rows of mutually consuming pairs are
/// swapped (every diagonal entry stays non-zero, so the alignment does not trigger):
/// every column is right.
#[test]
fn every_column_of_a_partly_misaligned_batch_is_right() {
    let a = eco(3000, 81);
    let n = a.n();
    // swap rows (i, j) for pairs where a_ij and a_ji are both non-zero
    let has =
        |i: usize, j: usize| a.rowidx()[a.colptr()[j]..a.colptr()[j + 1]].binary_search(&i).is_ok();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut swapped = 0;
    'outer: for j in 0..n {
        for p in a.colptr()[j]..a.colptr()[j + 1] {
            let i = a.rowidx()[p];
            if i > j && perm[i] == i && perm[j] == j && has(j, i) {
                perm.swap(i, j);
                swapped += 1;
                if swapped == 25 {
                    break 'outer;
                }
                break;
            }
        }
    }
    assert!(swapped >= 5, "test matrix has only {swapped} mutually consuming pairs");
    let t: Vec<(usize, usize, f64)> = (0..n)
        .flat_map(|j| (a.colptr()[j]..a.colptr()[j + 1]).map(move |p| (p, j)))
        .map(|(p, j)| (perm[a.rowidx()[p]], j, a.values()[p]))
        .collect();
    let m = Csc::from_triplets(n, t);
    for name in ["fastlca-f64", "fastlca-mixed"] {
        for k in [1usize, 5, 8, 16, 17, 40] {
            let s = factor(name, &m);
            let mut b = vec![0f64; n * k];
            let mut reference = vec![0f64; n * k];
            for c in 0..k {
                let fu = (c * 389 + 17) % n;
                let mut e = vec![0f64; n];
                e[fu] = 1.0;
                reference[c * n..(c + 1) * n].copy_from_slice(&lu_solution(&a, &e, false));
                b[c * n + perm[fu]] = 1.0;
            }
            let mut x = b.clone();
            solve(&s, &mut x, false).unwrap_or_else(|why| panic!("{name} k={k}: {why}"));
            for c in 0..k {
                let e = rel_diff(&x[c * n..(c + 1) * n], &reference[c * n..(c + 1) * n]);
                assert!(e < 1e-8, "{name}: batch of {k}, column {c}: {e:e}");
            }
        }
    }
}

/// A dense block (input-output table) coupled with a weak-diagonal process block; every
/// solve is right, not only the first two, and zero demands use up nothing.
#[test]
fn dense_matrices_stay_checked() {
    let (nd, nw) = (300usize, 120usize);
    let n = nd + nw;
    let w = weak_block(nw, 0);
    let mut t = Vec::new();
    for j in 0..nd {
        for i in 0..nd {
            let v = if i == j {
                1.0
            } else {
                -0.5 / nd as f64 * (1.0 + ((i * 7 + j * 3) % 5) as f64 / 5.0)
            };
            t.push((i, j, v));
        }
    }
    for j in 0..nw {
        for p in w.colptr()[j]..w.colptr()[j + 1] {
            t.push((nd + w.rowidx()[p], nd + j, w.values()[p]));
        }
    }
    let a = Csc::from_triplets(n, t);
    assert!(
        a.nnz() > 64 * n,
        "the test matrix must count as dense ({} entries for n = {n})",
        a.nnz()
    );
    for name in ["fastlca-f64", "fastlca-mixed"] {
        let s = factor(name, &a);
        // two zero demands first
        for _ in 0..2 {
            let mut z = vec![0f64; n];
            s.solve(&mut z).unwrap();
            assert!(z.iter().all(|&v| v == 0.0));
        }
        for q in 0..8 {
            let mut xt = vec![0f64; n];
            // the first demands in the table part, the later ones reach everything
            let hi = if q < 2 { nd } else { n };
            for r in 0..6 {
                xt[(q * 41 + r * 17) % hi] = 1.0 + r as f64;
            }
            let mut b = vec![0f64; n];
            a.matvec(&xt, &mut b);
            let mut x = b.clone();
            solve(&s, &mut x, false).unwrap_or_else(|why| panic!("{name} solve {q}: {why}"));
            let e = rel_diff(&x, &xt);
            assert!(e < 1e-8, "{name}: solve {q} on one factorization: {e:e}");
        }
    }
}

/// A change of units on both sides (rows and columns scaled by powers of ten over 24
/// decades) changes neither the answer nor the path.
#[test]
fn two_sided_scaling_keeps_the_answer_and_the_path() {
    let a = eco(3000, 83);
    let n = a.n();
    let dec =
        |i: usize, salt: usize| 10f64.powi(((i * 2654435761usize + salt * 97) % 25) as i32 - 12);
    let dr: Vec<f64> = (0..n).map(|i| dec(i, 1)).collect();
    let dc: Vec<f64> = (0..n).map(|j| dec(j, 2)).collect();
    let mut m = a.clone();
    for j in 0..n {
        for p in a.colptr()[j]..a.colptr()[j + 1] {
            m.values_mut()[p] *= dr[a.rowidx()[p]] * dc[j];
        }
    }
    let mut b = vec![0f64; n];
    b[n / 2] = 1.0;
    let x0 = lu_solution(&a, &b, false);
    // (Dr A Dc) y = Dr b, x = Dc y
    let rhs: Vec<f64> = b.iter().zip(&dr).map(|(v, d)| v * d).collect();
    for name in ["fastlca-f64", "fastlca-mixed"] {
        let sym = Symbolic::new(&m, &opts(name)).unwrap();
        let s = sym.factor(&m).unwrap();
        let mut y = rhs.clone();
        solve(&s, &mut y, false).unwrap_or_else(|why| panic!("{name}: {why}"));
        let x: Vec<f64> = y.iter().zip(&dc).map(|(v, d)| v * d).collect();
        assert!(rel_diff(&x, &x0) < 1e-9, "{name}: {:e}", rel_diff(&x, &x0));
        assert!(
            !s.info().contains("threshold-pivoting") && !s.info().contains("rows-matched"),
            "{name}: took a rescue path: {}",
            s.info()
        );
    }
}

/// A rescue factorizes the values of the last factorization. After `refactor_values`
/// with values far from the first ones, the solves are solves of the new matrix, forward
/// and transposed, on a matrix that needs a rescue for every solve. Also when the rows
/// were aligned: the analysis is of a matrix with a strong entry per column, in another
/// row order than the columns, and the values that are factorized have 1e-7 there.
#[test]
fn a_rescue_takes_the_values_of_the_last_refactor() {
    let w = weak_block(300, 200);
    let mut strong = w.clone();
    for j in 0..300 {
        let p = (w.colptr()[j]..w.colptr()[j + 1]).find(|&p| w.rowidx()[p] == j).unwrap();
        strong.values_mut()[p] = 10.0;
    }
    for (label, analyzed, w) in [
        ("weak block", w.clone(), w.clone()),
        ("rows aligned, then weak values", permuted_rows(&strong, 11), permuted_rows(&w, 11)),
    ] {
        let n = w.n();
        let mut state = 7u64;
        let other = moved(&w, 0.9, &mut state);
        for name in ["fastlca-f64", "fastlca-mixed"] {
            let mut s = Symbolic::new(&analyzed, &opts(name)).unwrap().factor(&w).unwrap();
            assert_eq!(
                s.info().contains("rows-aligned"),
                label != "weak block",
                "{label}: {}",
                s.info()
            );
            for (stage, m) in
                [("first values", &w), ("refactor_values", &other), ("the first values again", &w)]
            {
                if stage != "first values" {
                    s.refactor_values(m.values()).unwrap();
                }
                // (after three solves in a row that needed it, a rescue is where solves start)
                for (transpose, shift) in [(false, 0), (true, 0), (false, 1), (true, 1)] {
                    let xt: Vec<f64> = (0..n).map(|i| 1.0 + ((i + shift) % 3) as f64).collect();
                    let mut x = vec![0f64; n];
                    if transpose {
                        m.matvec_transposed(&xt, &mut x)
                    } else {
                        m.matvec(&xt, &mut x)
                    }
                    solve(&s, &mut x, transpose).unwrap_or_else(|why| {
                        panic!("{label} {name} {stage} transpose={transpose}: {why}")
                    });
                    assert!(
                        rel_diff(&x, &xt) < 1e-8,
                        "{label} {name} {stage} transpose={transpose}: {:e}",
                        rel_diff(&x, &xt)
                    );
                }
                // the first rescue, made from these values, is enough: one kept from the
                // values before would send the solves on to threshold pivoting
                let info = s.info();
                assert!(
                    info.contains("rows-matched"),
                    "{label} {name} {stage}: not solved by the first rescue: {info}"
                );
            }
        }
    }
}

/// Single-precision factors of a matrix whose rows are not in the order of its columns.
/// `Precision::F32` does not align rows, so the big front meets a zero pivot, is refused,
/// and its block is factorized with pivoting. That is a factorization and a solution to
/// single precision in every build, a debug build included: nothing may read the pivots
/// the refused front has not set.
#[test]
fn f32_factors_of_rows_in_another_order_are_factors_in_a_debug_build() {
    let a = permuted_rows(&eco(3000, 73), 11);
    let n = a.n();
    let exact = factor("fastlca-f64", &a);
    let single = factor("fastlca-f32", &a);
    for j in [0, n / 3, n - 1] {
        let mut b = vec![0.0; n];
        b[j] = 1.0;
        let mut x = b.clone();
        exact.solve(&mut b).unwrap();
        single.solve(&mut x).unwrap();
        let scale = b.iter().fold(0f64, |m, v| m.max(v.abs()));
        let worst = b.iter().zip(&x).fold(0f64, |m, (p, q)| m.max((p - q).abs()));
        assert!(
            worst <= 1e-3 * scale,
            "demand {j}: {worst:e} against a largest value of {scale:e}"
        );
    }
}

/// A right-hand side below the normal range (its largest value under 2.2e-308) solves
/// with the check on as it does with the check off. The check scales each column by a
/// power of two first, and that power must be right for a subnormal number too.
#[test]
fn a_subnormal_right_hand_side_is_solved() {
    // A = [ 1.0 -0.5  0.0 ]      the first column of A⁻¹ is (97, 20, 6) / 87
    //     [-0.2  1.0 -0.1 ]
    //     [ 0.0 -0.3  1.0 ]
    let a = Csc::new(
        3,
        vec![0, 2, 5, 7],
        vec![0, 1, 0, 1, 2, 1, 2],
        vec![1.0, -0.2, -0.5, 1.0, -0.3, -0.1, 1.0],
    )
    .unwrap();
    let unit = [97.0 / 87.0, 20.0 / 87.0, 6.0 / 87.0];
    let tiny = f64::from_bits(1); // 5e-324, the spacing of the numbers down there
    for name in ["fastlca-f64", "fastlca-mixed", "fastlca-f64-nocheck"] {
        let s = factor(name, &a);
        for top in [1e-300, 1e-307, 3e-308, 1e-310, 4e-320, 5e-324] {
            // alone, and as the second column next to a demand of 1
            let mut x = vec![top, 0.0, 0.0];
            s.solve(&mut x).unwrap_or_else(|why| panic!("{name} {top:e}: {why}"));
            let mut both = vec![1.0, 0.0, 0.0, top, 0.0, 0.0];
            s.solve(&mut both).unwrap_or_else(|why| panic!("{name} {top:e}, second column: {why}"));
            for (label, x) in [("alone", &x[..]), ("second column", &both[3..])] {
                for i in 0..3 {
                    let exact = unit[i] * top;
                    assert!(
                        (x[i] - exact).abs() <= 4.0 * tiny + 1e-12 * exact,
                        "{name} {top:e} {label}: x[{i}] = {:e}, exact {exact:e}",
                        x[i]
                    );
                }
            }
            assert!((both[0] - unit[0]).abs() < 1e-12, "{name} {top:e}: {both:?}");
        }
    }
}
