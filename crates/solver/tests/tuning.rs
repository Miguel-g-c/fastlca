//! `Tuning`: the experiment settings travel in the options of each solver. Two solvers
//! with two settings, in one process, give the two behaviors.
mod common;

use common::{backward_error, eco};
use fastlca_solver::{Cache, Csc, Factorization, Options, Precision, SolvedBy, Symbolic, Tuning};
use fastlca_test_matrices as test_matrices;

/// The solution of an 8-column batch (the size from which a dense block in mixed
/// precision gets f64 factors), as bits; every column must solve the system.
fn batch(a: &Csc, opts: Options) -> Vec<u64> {
    let lu = Symbolic::new(a, &opts).and_then(|sym| sym.factor(a)).unwrap();
    solved(a, &lu, &format!("{opts:?}"))
}

fn solved(a: &Csc, lu: &Factorization, label: &str) -> Vec<u64> {
    let (n, q) = (a.n(), 8);
    let b: Vec<f64> = (0..n * q).map(|i| ((i * 7919) % 23) as f64 - 11.0).collect();
    let mut x = b.clone();
    lu.solve(&mut x).unwrap();
    for c in 0..q {
        let e = backward_error(a, &x[c * n..(c + 1) * n], &b[c * n..(c + 1) * n], false);
        assert!(e < 1e-13, "{label}, column {c}: backward error {e:e}");
    }
    x.iter().map(|v| v.to_bits()).collect()
}

/// One dense block (120 entries per column), big enough for a front with LAPACK-size
/// pivot blocks.
fn table() -> Csc {
    test_matrices::dense(900, 0.134, 11)
}

fn tuned(change: impl FnOnce(&mut Tuning)) -> Tuning {
    let mut t = Tuning::default();
    change(&mut t);
    t
}

/// Mixed precision on a dense table: a batch is solved with f64 factors made on first
/// need, so it is the f64 answer bit for bit. A solver told not to promote refines the
/// f32 solves instead: another answer, as accurate. Both in one process.
#[test]
fn two_solvers_with_two_tunings_give_the_two_behaviors() {
    let a = table();
    let f64_answer = batch(&a, Options::new(Precision::F64));
    let promoted = batch(&a, Options::new(Precision::Mixed));
    let refined =
        batch(&a, Options::new(Precision::Mixed).tuning(tuned(|t| t.promote_to_f64 = false)));
    assert!(promoted == f64_answer, "the default promotes: f64 factors");
    assert!(refined != f64_answer, "without promotion: f32 factors, refined");
    // the first solver again, after the other one ran: its setting is its own
    assert!(batch(&a, Options::new(Precision::Mixed)) == f64_answer);
}

/// Each setting that changes the arithmetic gives an answer as accurate as the default
/// (`batch` checks every column), and the same bits from two solvers.
///
/// This does not show that the setting reaches the kernel it names. Each pair of kernels
/// does the same arithmetic in another order, so whether their bits differ depends on
/// the BLAS: with OpenBLAS's Sandybridge kernel (no FMA), the LAPACK path of the chain's
/// small fronts gives the bits of the hand-written one. The report of the feature `profile` shows
/// where `try_without_pivoting` and `small_front_flops` send a front (`tests/profile.rs`); nothing shows
/// it for `hand_kernel_columns`.
#[test]
fn each_setting_solves_as_accurately_and_gives_the_same_bits_twice() {
    let (table, chain) = (table(), eco(3000, 5));
    let plain = Options::new(Precision::F64);
    for (a, tuning, name) in [
        (&table, Tuning::default(), "table"),
        (&chain, Tuning::default(), "chain"),
        // the table is one front of 900 pivots: elimination without pivoting, or with
        (&table, tuned(|t| t.try_without_pivoting = false), "try_without_pivoting"),
        // the chain is thousands of small fronts: by hand, or through LAPACK
        (&chain, tuned(|t| t.small_front_flops = 0), "small_front_flops"),
        // and its batch solves take the hand-written kernels, or the BLAS
        (&chain, tuned(|t| t.hand_kernel_columns = 0), "hand_kernel_columns"),
    ] {
        assert!(
            batch(a, plain.tuning(tuning)) == batch(a, plain.tuning(tuning)),
            "{name}: two solvers, one tuning"
        );
    }
}

/// Two dense groups of processes. Every process of the first uses, and is used by, the
/// first `link` of the second, so the first group is eliminated as one front with rows
/// below its pivots. Diagonal 20, the rest of a column sums to under 12.
fn two_groups(first: usize, second: usize, link: usize) -> Csc {
    let n = first + second;
    let mut t = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let (in_first_i, in_first_j) = (i < first, j < first);
            let other = if in_first_i { j } else { i };
            if i == j || in_first_i == in_first_j || other - first < link {
                t.push((
                    i,
                    j,
                    if i == j { 20.0 } else { -(((i * 31 + j * 17) % 13) as f64 + 1.0) * 1e-3 },
                ));
            }
        }
    }
    Csc::from_triplets(n, t)
}

/// `small_front_flops` is a limit on the work of a front, not a promise that every front below
/// it is eliminated by hand: a front with as many pivots as the blocked LU takes goes
/// there whatever the limit says, and the answer is right. Without the check, so that a
/// wrong factor shows.
#[test]
fn the_largest_small_front_limit_keeps_big_fronts_right() {
    let a = two_groups(1000, 1000, 100);
    let n = a.n();
    let b: Vec<f64> = (0..n * 8).map(|i| ((i * 7919) % 23) as f64 - 11.0).collect();
    for precision in [Precision::F64, Precision::Mixed] {
        let opts =
            Options::new(precision).check(false).tuning(tuned(|t| t.small_front_flops = u64::MAX));
        let lu = Symbolic::new(&a, &opts).and_then(|sym| sym.factor(&a)).unwrap();
        let (mut one, mut eight) = (b[..n].to_vec(), b.clone());
        lu.solve(&mut one).unwrap();
        lu.solve(&mut eight).unwrap();
        let e = backward_error(&a, &one, &b[..n], false);
        assert!(e < 1e-13, "{precision:?}, one column: backward error {e:e}");
        for c in 0..8 {
            let e = backward_error(&a, &eight[c * n..(c + 1) * n], &b[c * n..(c + 1) * n], false);
            assert!(e < 1e-13, "{precision:?}, column {c} of 8: backward error {e:e}");
        }
    }
}

/// `sequential_root`: with four threads and one front that holds most of the work (a
/// root of 1,013 pivots, 84% of the flops, over 283 smaller fronts), the factorization
/// is the one a single thread makes, bit for bit. The test sees the setting only because
/// four threads without it give other last bits than one thread on this matrix: that is
/// asserted first.
#[test]
fn a_sequential_root_factorizes_as_one_thread_does() {
    let a = eco(6000, 5);
    let plain = Options::new(Precision::F64);
    let one = batch(&a, plain);
    assert!(
        batch(&a, plain.threads(4)) != one,
        "four threads give the bits of one without the setting: this test can no longer see whether `sequential_root` acts"
    );
    assert!(batch(&a, plain.threads(4).tuning(tuned(|t| t.sequential_root = true))) == one);
}

/// No setting shapes the analysis: `with_options` keeps it, and the factorization
/// follows the new setting.
#[test]
fn a_symbolic_with_another_tuning_shares_the_analysis() {
    let a = table();
    let sym = Symbolic::new(&a, &Options::new(Precision::Mixed)).unwrap();
    let other = sym
        .with_options(sym.options().tuning(tuned(|t| t.promote_to_f64 = false)))
        .expect("the same analysis");
    assert!(other.ptr_eq(&sym));
    assert!(!other.options().tuning.promote_to_f64 && sym.options().tuning.promote_to_f64);
    let (promoted, refined) = (
        solved(&a, &sym.factor(&a).unwrap(), "default"),
        solved(&a, &other.factor(&a).unwrap(), "promote off"),
    );
    assert!(promoted != refined);
}

/// The factors a cache keeps are those of one tuning: a caller with another one gets its
/// own.
#[test]
fn the_cache_keeps_factors_per_tuning() {
    let a = eco(2000, 5);
    let once = |cache: &Cache, tuning: Tuning| {
        let mut b = vec![0.0; a.n()];
        b[3] = 1.0;
        cache.solve_once(&a, &mut b, &Options::new(Precision::F64).tuning(tuning), false).unwrap()
    };
    let cache = Cache::new();
    let default = Tuning::default();
    assert_eq!(
        [once(&cache, default), once(&cache, default), once(&cache, default)],
        [SolvedBy::Gmres, SolvedBy::NewFactorization, SolvedBy::KeptFactors]
    );
    assert_eq!(
        once(&cache, tuned(|t| t.try_without_pivoting = false)),
        SolvedBy::NewFactorization,
        "another tuning: its own factors"
    );
    assert_eq!(once(&cache, tuned(|t| t.try_without_pivoting = false)), SolvedBy::KeptFactors);
}
