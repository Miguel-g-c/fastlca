//! One matrix of two databases (a process database with an input-output table), and any
//! matrix of several loops: each loop gets a GMRES of its own, with the preconditioner that
//! [`Preconditioner::Auto`] picks for its own entries.
mod common;

use fastlca_solver::iterative::{GmresPlan, GmresStats, Preconditioner};
use fastlca_solver::{Cache, CacheConfig, Csc, Gmres, Options, Precision, SolvedBy};

/// The rule `Auto` applies to a loop, read here on a whole matrix: the diagonal when it
/// has more than 64 entries per column, else Gauss–Seidel in supply-chain order.
fn whole_matrix_rule(a: &Csc) -> Preconditioner {
    if a.nnz() > 64 * a.n() { Preconditioner::Jacobi } else { Preconditioner::BtfGaussSeidel }
}

/// A dense input-output table of 1,200 rows, all one loop, 360 entries per column.
fn io_table() -> Csc {
    fastlca_test_matrices::dense(1200, 0.3, 5)
}

/// `table` and `buyers` processes outside its loop, each buying one of its products.
fn bought(table: &Csc, buyers: usize) -> Csc {
    let m = table.n();
    let links: Vec<(usize, usize, f64)> = (0..buyers).map(|k| ((k * 7) % m, m + k, -0.1)).collect();
    combine(
        &[table, &Csc::from_triplets(buyers, (0..buyers).map(|i| (i, i, 1.0)).collect())],
        &links,
    )
}

/// An ecoinvent-like database, whose loop has 1,535 rows, and an input-output database:
/// `io_table` and 300 processes that buy from it, so that it is reduced to
/// its loop when solved alone. Each database alone then runs GMRES on the same block as
/// in the matrix of both.
fn eco_and_io() -> (Csc, Csc) {
    (common::eco(4000, 1), bought(&io_table(), 300))
}

/// A loop of `m` processes, each buying half a unit from the next.
fn ring(m: usize) -> Csc {
    Csc::from_triplets(m, (0..m).flat_map(|i| [(i, i, 1.0), ((i + 1) % m, i, -0.5)]).collect())
}

/// A loop of 1,000 processes, each buying 0.999 of a unit from the next: the diagonal
/// alone is a poor preconditioner there (GMRES with Jacobi would need about as many
/// products as rows and declines), Gauss–Seidel in supply-chain order an almost exact one.
fn tight_ring() -> Csc {
    let m = 1000;
    Csc::from_triplets(m, (0..m).flat_map(|i| [(i, i, 1.0), ((i + 1) % m, i, -0.999)]).collect())
}

/// `io_table` and `tight_ring`, tied by one link that makes the table's loop the one
/// solved first: a link from a column of the table for A x = b, from a row of it for
/// Aᵀ x = b (the database of the column comes first in A, of the row in Aᵀ).
fn table_then_tight_ring(transpose: bool) -> Csc {
    let m = io_table().n();
    let link = if transpose { (5, m + 7, -0.01) } else { (m + 7, 5, -0.01) };
    combine(&[&io_table(), &tight_ring()], &[link])
}

/// The databases on the diagonal one after another, and `links` (row, column, value) in
/// the indices of the whole.
fn combine(parts: &[&Csc], links: &[(usize, usize, f64)]) -> Csc {
    let n = parts.iter().map(|m| m.n()).sum();
    let mut t = links.to_vec();
    let mut at = 0;
    for m in parts {
        for j in 0..m.n() {
            t.extend(
                (m.colptr()[j]..m.colptr()[j + 1])
                    .map(|p| (at + m.rowidx()[p], at + j, m.values()[p])),
            );
        }
        at += m.n();
    }
    Csc::from_triplets(n, t)
}

fn diagonal(a: &Csc, j: usize) -> f64 {
    (a.colptr()[j]..a.colptr()[j + 1]).find(|&p| a.rowidx()[p] == j).map(|p| a.values()[p]).unwrap()
}

/// 40 one-way links between the databases of `eco_and_io`, at 1% of the diagonal of
/// their column: the processes of `eco` buy products of `io` (`eco_buys`), or the reverse.
fn links(eco: &Csc, io: &Csc, eco_buys: bool) -> Vec<(usize, usize, f64)> {
    let n1 = eco.n();
    (0..40)
        .map(|k| {
            let (e, i) = ((k * 97) % n1, (k * 31) % io.n());
            if eco_buys {
                (n1 + i, e, -0.01 * diagonal(eco, e))
            } else {
                (e, n1 + i, -0.01 * diagonal(io, i))
            }
        })
        .collect()
}

/// GMRES from zero, at the tolerance of the cache, 60 vectors per cycle, 150 products.
fn gmres(
    a: &Csc,
    transpose: bool,
    preconditioner: Preconditioner,
    b: &[f64],
) -> (GmresStats, Vec<f64>) {
    let mut x = vec![0.0; a.n()];
    let st = GmresPlan::new(a, transpose, preconditioner)
        .unwrap()
        .solve(a, b, &mut x, 1e-15, 60, 150)
        .unwrap();
    (st, x)
}

/// The products of each database of `eco_and_io` solved alone for its part of `b`.
fn alone(eco: &Csc, io: &Csc, transpose: bool, preconditioner: Preconditioner, b: &[f64]) -> usize {
    let n1 = eco.n();
    gmres(eco, transpose, preconditioner, &b[..n1]).0.matvecs
        + gmres(io, transpose, preconditioner, &b[n1..]).0.matvecs
}

fn backward_error(a: &Csc, x: &[f64], b: &[f64], transpose: bool) -> f64 {
    let mut r = vec![0.0; a.n()];
    a.componentwise_backward_error(x, b, &mut r, transpose)
}

/// The average over the whole matrix says Jacobi, which does not suit the loop of `eco`:
/// with a GMRES per loop, the products are about those of the two databases alone.
#[test]
fn two_loops_take_about_the_products_of_their_databases_alone() {
    let (eco, io) = eco_and_io();
    let a = combine(&[&eco, &io], &links(&eco, &io, true));
    assert!(a.nnz() > 64 * a.n());
    let b = vec![1.0; a.n()];
    for transpose in [false, true] {
        let apart = alone(&eco, &io, transpose, Preconditioner::Auto, &b);
        let (st, _) = gmres(&a, transpose, Preconditioner::Auto, &b);
        assert!(
            st.converged && st.matvecs <= apart + 2,
            "t={transpose}: {st:?}, {apart} products apart"
        );
    }
}

/// The one-shot solve answers a matrix of two databases by GMRES, with links from either
/// database to the other, in both orientations, and its answer is accurate on the whole
/// matrix (not only on each loop): componentwise backward error at most 1e-12, below
/// the default check tolerance.
#[test]
fn the_one_shot_solve_of_two_databases_is_gmres_and_accurate_on_the_whole_matrix() {
    let (eco, io) = eco_and_io();
    let options = Options::new(Precision::F64);
    assert!(1e-12 <= options.check_tolerance);
    for eco_buys in [true, false] {
        let a = combine(&[&eco, &io], &links(&eco, &io, eco_buys));
        let b: Vec<f64> = (0..a.n()).map(|i| 1.0 + (i % 7) as f64).collect();
        for transpose in [false, true] {
            let mut x = b.clone();
            let via = Cache::new().solve_once(&a, &mut x, &options, transpose).unwrap();
            let e = backward_error(&a, &x, &b, transpose);
            assert!(
                via == SolvedBy::Gmres && e <= 1e-12,
                "eco_buys={eco_buys} t={transpose}: {via:?}, backward error {e:.1e}"
            );
        }
    }
}

/// An explicit `Jacobi` is used for both loops, as the caller said: the products are
/// those of each database alone with Jacobi, not those of `Auto`.
#[test]
fn an_explicit_jacobi_is_used_for_both_loops() {
    let (eco, io) = eco_and_io();
    let a = combine(&[&eco, &io], &[]);
    let b = vec![1.0; a.n()];
    for transpose in [false, true] {
        let (st, _) = gmres(&a, transpose, Preconditioner::Jacobi, &b);
        let (auto, _) = gmres(&a, transpose, Preconditioner::Auto, &b);
        assert!(st.converged, "t={transpose}: {st:?}");
        assert_eq!(
            st.matvecs,
            alone(&eco, &io, transpose, Preconditioner::Jacobi, &b),
            "t={transpose}"
        );
        assert_ne!(st.matvecs, auto.matvecs, "t={transpose}");
    }
}

/// Three databases, each one loop of 1,000 rows or more, tied by one-way links.
#[test]
fn three_big_loops_are_solved() {
    let a =
        combine(&[&ring(1000), &ring(1100), &ring(1200)], &[(1005, 3, -0.1), (2107, 1009, -0.1)]);
    let b: Vec<f64> = (0..a.n()).map(|i| 1.0 + (i % 5) as f64).collect();
    for transpose in [false, true] {
        let (st, x) = gmres(&a, transpose, Preconditioner::Auto, &b);
        let e = backward_error(&a, &x, &b, transpose);
        assert!(st.converged && e <= 1e-12, "t={transpose}: {st:?}, backward error {e:.1e}");
    }
}

/// An ecoinvent-like database and 200 processes outside its loop that each buy from every
/// one of its 4,000 processes: on the whole, more than 64 entries per column.
fn eco_and_dense_buyers() -> Csc {
    let eco = common::eco(4000, 1);
    let m = eco.n();
    let buyers = 200;
    let links: Vec<(usize, usize, f64)> =
        (0..buyers).flat_map(|k| (0..m).map(move |i| (i, m + k, -1e-5))).collect();
    combine(
        &[&eco, &Csc::from_triplets(buyers, (0..buyers).map(|i| (i, i, 1.0)).collect())],
        &links,
    )
}

/// `Auto` reads the entries of the loop GMRES runs on, not those of the whole matrix: the
/// same bits and products as the preconditioner its loop calls for, given explicitly. The
/// table bought from by 6,000 processes has fewer than 64 entries per column on the whole
/// and gets Jacobi, the rule of its loop; the process database beside dense columns of
/// processes outside its loop has more on the whole and gets Gauss–Seidel. A second loop
/// of 200 rows is read on its own entries too.
#[test]
fn auto_reads_the_entries_of_the_loop() {
    let (eco, table) = (common::eco(4000, 1), io_table());
    let io_bought = bought(&table, 6000);
    let eco_bought = eco_and_dense_buyers();
    assert_eq!(whole_matrix_rule(&io_bought), Preconditioner::BtfGaussSeidel);
    assert_eq!(whole_matrix_rule(&eco_bought), Preconditioner::Jacobi);
    let eco_ring = combine(&[&eco, &ring(200)], &[]);
    let gauss_seidel = Preconditioner::BtfGaussSeidel;
    for (name, a, rule) in [
        ("eco", &eco, gauss_seidel),
        ("io table", &table, Preconditioner::Jacobi),
        ("eco and a loop of 200", &eco_ring, gauss_seidel),
        ("io bought from", &io_bought, Preconditioner::Jacobi),
        ("eco beside dense buyers", &eco_bought, gauss_seidel),
    ] {
        let b = vec![1.0; a.n()];
        for transpose in [false, true] {
            let (want, x_want) = gmres(a, transpose, rule, &b);
            let (got, x) = gmres(a, transpose, Preconditioner::Auto, &b);
            assert!(
                want.converged && got.matvecs == want.matvecs,
                "{name} t={transpose}: {got:?} against {want:?}"
            );
            assert!(
                x.iter().zip(&x_want).all(|(p, q)| p.to_bits() == q.to_bits()),
                "{name} t={transpose}: other bits"
            );
        }
    }
}

/// A loop whose part of the right-hand side is zero is skipped: from any initial guess, x
/// is exactly zero there, and the products are those of the other database alone.
#[test]
fn a_loop_with_a_zero_right_hand_side_is_skipped() {
    let (eco, io) = eco_and_io();
    let a = combine(&[&eco, &io], &[]);
    let (n1, n) = (eco.n(), a.n());
    for (zero, other, part) in [(0..n1, n1..n, &io), (n1..n, 0..n1, &eco)] {
        let mut b = vec![1.0; n];
        b[zero.clone()].fill(0.0);
        for transpose in [false, true] {
            let mut x = vec![1.0; n];
            let st = GmresPlan::new(&a, transpose, Preconditioner::Auto)
                .unwrap()
                .solve(&a, &b, &mut x, 1e-15, 60, 150)
                .unwrap();
            let mut y = vec![1.0; part.n()];
            let want = GmresPlan::new(part, transpose, Preconditioner::Auto)
                .unwrap()
                .solve(part, &b[other.clone()], &mut y, 1e-15, 60, 150)
                .unwrap();
            assert!(
                st.converged && st.matvecs == want.matvecs,
                "zero on {zero:?} t={transpose}: {st:?} against {want:?}"
            );
            assert!(x[zero.clone()].iter().all(|&v| v == 0.0), "zero on {zero:?} t={transpose}");
        }
    }
}

/// Links both ways between the two databases make one loop of the two: one GMRES fewer
/// than with a link one way. `Auto` reads the entries of that loop: Jacobi (more than 64
/// per column), where the loop of the process database alone takes Gauss–Seidel. With no
/// other cycle in the matrix (a ring for the process database), that is the bits and
/// products of Jacobi given explicitly.
#[test]
fn links_both_ways_make_one_loop() {
    let (eco, io) = eco_and_io();
    let n1 = eco.n();
    // row 0 of `eco` is in its loop, row 0 of `io` in the table's
    let both_ways = combine(
        &[&eco, &io],
        &[(n1, 0, -0.01 * diagonal(&eco, 0)), (0, n1, -0.01 * diagonal(&io, 0))],
    );
    let one_way = combine(&[&eco, &io], &[(n1, 0, -0.01 * diagonal(&eco, 0))]);
    assert_eq!(
        (whole_matrix_rule(&both_ways), whole_matrix_rule(&eco)),
        (Preconditioner::Jacobi, Preconditioner::BtfGaussSeidel)
    );
    let b = vec![1.0; both_ways.n()];
    for transpose in [false, true] {
        let (merged, _) = gmres(&both_ways, transpose, Preconditioner::Auto, &b);
        let (apart, _) = gmres(&one_way, transpose, Preconditioner::Auto, &b);
        assert!(
            merged.converged && apart.converged && merged.loops + 1 == apart.loops,
            "t={transpose}: {merged:?} against {apart:?}"
        );
    }
    let process = ring(1500);
    let a = combine(&[&process, &io], &[(1500, 0, -0.01), (0, 1500, -0.01 * diagonal(&io, 0))]);
    assert_eq!(whole_matrix_rule(&process), Preconditioner::BtfGaussSeidel);
    let b = vec![1.0; a.n()];
    for transpose in [false, true] {
        let (want, x_want) = gmres(&a, transpose, Preconditioner::Jacobi, &b);
        let (got, x) = gmres(&a, transpose, Preconditioner::Auto, &b);
        assert!(
            want.converged && got.loops == 1 && got.matvecs == want.matvecs,
            "t={transpose}: {got:?} against {want:?}"
        );
        assert!(
            x.iter().zip(&x_want).all(|(p, q)| p.to_bits() == q.to_bits()),
            "t={transpose}: other bits"
        );
    }
}

/// A loop that declines after another converged fails the whole solve: with `Jacobi` the
/// table converges and the ring then declines. The products of the table count, the
/// backward error is the one the ring reached (finite, above the table's), and with
/// `Auto` (Gauss–Seidel on the ring) both converge.
#[test]
fn a_loop_that_declines_after_another_converged_fails_the_solve() {
    let m = io_table().n();
    for transpose in [false, true] {
        let a = table_then_tight_ring(transpose);
        let b: Vec<f64> = (0..a.n()).map(|i| 1.0 + (i % 7) as f64).collect();
        let (first, _) = gmres(&io_table(), transpose, Preconditioner::Jacobi, &b[..m]);
        let (ring, _) = gmres(&tight_ring(), transpose, Preconditioner::Jacobi, &b[m..]);
        let (st, _) = gmres(&a, transpose, Preconditioner::Jacobi, &b);
        assert!(
            first.converged && !ring.converged,
            "t={transpose}: the table alone {first:?}, the ring alone {ring:?}"
        );
        assert!(
            !st.converged
                && st.backward_error.is_finite()
                && st.backward_error > first.backward_error
                && st.matvecs >= first.matvecs,
            "t={transpose}: {st:?}, the table alone {first:?}"
        );
        assert!(gmres(&a, transpose, Preconditioner::Auto, &b).0.converged, "t={transpose}");
    }
}

/// The one-shot solve with `Gmres::Jacobi` on the same matrix: GMRES declines on the ring
/// after the table converged, and the cache factorizes, to an accurate answer. With the
/// default `Gmres::Auto` it is GMRES.
#[test]
fn the_one_shot_solve_falls_back_when_a_later_loop_declines() {
    let options = Options::new(Precision::F64);
    for transpose in [false, true] {
        let a = table_then_tight_ring(transpose);
        let b: Vec<f64> = (0..a.n()).map(|i| 1.0 + (i % 7) as f64).collect();
        for (gmres, want) in
            [(Gmres::Jacobi, SolvedBy::NewFactorization), (Gmres::Auto, SolvedBy::Gmres)]
        {
            let mut x = b.clone();
            let via = Cache::with_config(CacheConfig::new().gmres(gmres))
                .solve_once(&a, &mut x, &options, transpose)
                .unwrap();
            let e = backward_error(&a, &x, &b, transpose);
            assert!(
                via == want && e <= 1e-12,
                "t={transpose} {gmres:?}: {via:?}, backward error {e:.1e}"
            );
        }
    }
}

/// The loops of a plan and its clones share what describes the pattern and nothing a solve
/// writes: a clone solves a matrix with other values while the original solves its own,
/// each with the bits of a plan of its own.
#[test]
fn a_clone_of_a_plan_solves_other_values_beside_the_original() {
    let (eco, io) = eco_and_io();
    let a = combine(&[&eco, &io], &links(&eco, &io, true));
    let mut m = a.clone();
    m.values_mut().iter_mut().enumerate().filter(|(k, _)| k % 3 == 0).for_each(|(_, v)| *v *= 1.01);
    let b: Vec<f64> = (0..a.n()).map(|i| 1.0 + (i % 7) as f64).collect();
    let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for transpose in [false, true] {
        let (want_a, want_m) = (
            gmres(&a, transpose, Preconditioner::Auto, &b).1,
            gmres(&m, transpose, Preconditioner::Auto, &b).1,
        );
        let mut original = GmresPlan::new(&a, transpose, Preconditioner::Auto).unwrap();
        let mut clone = original.clone();
        for _ in 0..2 {
            let (mut x, mut y) = (vec![0.0; a.n()], vec![0.0; a.n()]);
            assert!(
                clone.solve(&m, &b, &mut y, 1e-15, 60, 150).unwrap().converged,
                "t={transpose}"
            );
            assert!(
                original.solve(&a, &b, &mut x, 1e-15, 60, 150).unwrap().converged,
                "t={transpose}"
            );
            assert!(
                bits(&x) == bits(&want_a) && bits(&y) == bits(&want_m),
                "t={transpose}: other bits"
            );
        }
    }
}

/// Loops of these sizes, each process buying half a unit from the next, and 2,000
/// processes outside them, each buying from one process of the first loop.
fn rings(sizes: &[usize]) -> Csc {
    let parts: Vec<Csc> = sizes
        .iter()
        .map(|&m| ring(m))
        .chain([Csc::from_triplets(2000, (0..2000).map(|i| (i, i, 1.0)).collect())])
        .collect();
    let start: usize = sizes.iter().sum();
    let links: Vec<(usize, usize, f64)> =
        (0..2000).map(|k| (k % sizes[0], start + k, -0.25)).collect();
    combine(&parts.iter().collect::<Vec<_>>(), &links)
}

/// Every cycle of two rows or more is a loop with a GMRES of its own, whatever its size
/// beside the largest: the stats count one GMRES per loop for a demand on every process,
/// and the answer is accurate on the whole matrix.
#[test]
fn every_cycle_is_a_loop_with_a_gmres_of_its_own() {
    for sizes in [
        vec![1500, 2],
        vec![1500, 96],
        vec![1500, 97],
        vec![1500, 999],
        vec![1500, 1000],
        vec![1500, 3, 40, 200],
    ] {
        let a = rings(&sizes);
        let b: Vec<f64> = (0..a.n()).map(|i| 1.0 + (i % 5) as f64).collect();
        for transpose in [false, true] {
            let (st, x) = gmres(&a, transpose, Preconditioner::Auto, &b);
            let e = backward_error(&a, &x, &b, transpose);
            assert!(
                st.converged && st.loops == sizes.len() && e <= 1e-12,
                "{sizes:?} t={transpose}: {st:?}, backward error {e:.1e}"
            );
        }
    }
}

/// A loop above 85% of the rows is a loop like any other: GMRES runs on it alone, and a
/// demand that does not reach it is answered by substitution, exactly.
#[test]
fn a_loop_above_85_percent_of_the_rows_is_solved_like_any_other() {
    let a = combine(
        &[&ring(1800), &Csc::from_triplets(200, (0..200).map(|i| (i, i, 2.0)).collect())],
        &[(5, 1800, -0.5)],
    );
    for transpose in [false, true] {
        // process 1801 buys from nothing, and nothing buys from it
        let mut b = vec![0.0; a.n()];
        b[1801] = 1.0;
        let (st, x) = gmres(&a, transpose, Preconditioner::Auto, &b);
        assert!(st.converged && st.loops == 0 && st.matvecs == 0, "t={transpose}: {st:?}");
        assert!(
            x.iter().enumerate().all(|(i, &v)| v == if i == 1801 { 0.5 } else { 0.0 }),
            "t={transpose}"
        );
        let b = vec![1.0; a.n()];
        let (st, x) = gmres(&a, transpose, Preconditioner::Auto, &b);
        let e = backward_error(&a, &x, &b, transpose);
        assert!(
            st.converged && st.loops == 1 && e <= 1e-12,
            "t={transpose}: {st:?}, backward error {e:.1e}"
        );
    }
}

/// A small xorshift generator: the matrices below are the same on every run.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// A value in [0, 1).
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Blocks of `sizes` processes (a loop for 2 or more: a ring, a random entry inside it and
/// an explicit zero) and `singletons` processes in no loop. The rows of every block are
/// scattered among the others' by a random numbering, the blocks come in a random supply
/// order, and each process buys from blocks before its own only (two values and an
/// explicit zero), so that no two blocks join into one loop. Returns the matrix and how
/// many loops it has.
fn interleaved_loops(seed: u64, sizes: &[usize], singletons: usize) -> (Csc, usize) {
    let mut random = Random(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let n: usize = sizes.iter().sum::<usize>() + singletons;
    let mut numbering: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        numbering.swap(i, random.below(i + 1));
    }
    let mut blocks: Vec<Vec<usize>> = Vec::new();
    let mut taken = 0;
    for &m in sizes.iter().chain(std::iter::repeat_n(&1, singletons)) {
        blocks.push(numbering[taken..taken + m].to_vec());
        taken += m;
    }
    for i in (1..blocks.len()).rev() {
        blocks.swap(i, random.below(i + 1));
    }
    let mut t = Vec::new();
    for (position, block) in blocks.iter().enumerate() {
        let m = block.len();
        for (k, &j) in block.iter().enumerate() {
            t.push((j, j, 1.0 + random.unit()));
            if m > 1 {
                t.push((block[(k + 1) % m], j, -0.4));
                t.push((block[random.below(m)], j, -0.1 * random.unit()));
                t.push((block[random.below(m)], j, 0.0));
            }
            if position > 0 {
                for v in [-0.05 * random.unit(), -0.05 * random.unit(), 0.0] {
                    let supplier = &blocks[random.below(position)];
                    t.push((supplier[random.below(supplier.len())], j, v));
                }
            }
        }
    }
    // (from_triplets sums duplicates: a diagonal may move a little)
    (Csc::from_triplets(n, t), sizes.iter().filter(|&&m| m > 1).count())
}

/// x of op(A) x = b by the factorization.
fn factorized(a: &Csc, b: &[f64], transpose: bool) -> Vec<f64> {
    let mut x = b.to_vec();
    common::solve(&common::factor("fastlca-f64", a), &mut x, transpose).unwrap();
    x
}

/// The largest difference of `x` to `want`, relative to the largest value of `want`.
fn relative_difference(x: &[f64], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0f64, |s, v| s.max(v.abs()));
    x.iter().zip(want).fold(0f64, |s, (p, q)| s.max((p - q).abs() / scale))
}

/// Loops of many sizes whose rows are scattered among each other's, each buying from
/// loops and processes earlier in the supply chain, with explicit zeros inside the loops
/// and on the links: every loop gets its GMRES, and the answer is the factorization's,
/// for the matrix the plan was made for, for other values through the same plan, and
/// through a clone solving other values beside the original.
#[test]
fn interleaved_loops_of_many_sizes_are_solved_like_the_factorization() {
    for seed in 1..=12u64 {
        let (a, loops) = interleaved_loops(seed, &[2, 3, 5, 17, 40, 2, 9, 130], 60);
        let n = a.n();
        let mut other = a.clone();
        other
            .values_mut()
            .iter_mut()
            .enumerate()
            .filter(|(k, _)| k % 3 == 1)
            .for_each(|(_, v)| *v *= 1.07);
        let mut random = Random(seed + 99);
        let b: Vec<f64> = (0..n).map(|_| random.unit() + 0.1).collect();
        for transpose in [false, true] {
            for preconditioner in
                [Preconditioner::Auto, Preconditioner::Jacobi, Preconditioner::BtfGaussSeidel]
            {
                let label = format!("seed {seed} t={transpose} {preconditioner:?}");
                let mut plan = GmresPlan::new(&a, transpose, preconditioner).unwrap();
                let mut clone = plan.clone();
                for (m, name) in [(&a, "a"), (&other, "other values")] {
                    let mut x = vec![0.0; n];
                    let st = plan.solve(m, &b, &mut x, 1e-15, 60, 150).unwrap();
                    let (e, d) = (
                        backward_error(m, &x, &b, transpose),
                        relative_difference(&x, &factorized(m, &b, transpose)),
                    );
                    assert!(
                        st.converged && st.loops == loops,
                        "{label} {name}: {st:?} ({loops} loops)"
                    );
                    assert!(
                        e <= 1e-12 && d <= 1e-10,
                        "{label} {name}: backward error {e:.1e}, difference {d:.1e}"
                    );
                }
                // the clone solves other values while the original solves `a`
                let (mut x, mut y) = (vec![0.0; n], vec![0.0; n]);
                assert!(
                    clone.solve(&other, &b, &mut y, 1e-15, 60, 150).unwrap().converged,
                    "{label}"
                );
                assert!(plan.solve(&a, &b, &mut x, 1e-15, 60, 150).unwrap().converged, "{label}");
                assert!(
                    relative_difference(&x, &factorized(&a, &b, transpose)) <= 1e-10,
                    "{label}: the original"
                );
                assert!(
                    relative_difference(&y, &factorized(&other, &b, transpose)) <= 1e-10,
                    "{label}: the clone"
                );
            }
        }
    }
}
