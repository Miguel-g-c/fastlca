//! Bit probe: one line per case with a hash of the bits of the solution. Two builds give
//! the same answers when the two outputs have an empty `diff`. Ignored by default:
//!
//! ```text
//! VECLIB_MAXIMUM_THREADS=1 FASTLCA_BITS_OUTPUT_FILE=/tmp/bits.txt \
//!     FASTLCA_BITS_MATRICES=/path/to/one.csc:/path/to/another.csc \
//!     cargo test --release --test bits -- --ignored --test-threads=1
//! ```
//!
//! The synthetic matrices are always probed; FASTLCA_BITS_MATRICES adds files (separated by
//! `:`). Without FASTLCA_BITS_OUTPUT_FILE the lines go to the standard output (`--nocapture`).
//!
//! Lines that hold `tol=tight` come from solves that are refined to rounding level. A
//! change in the order of the sums of the residual may move their last bits; every other
//! line must not change.
//!
//! The solves without a new factorization have a probe of their own, `gmres_bits`, on the
//! same matrices: GMRES on the loops of the matrix, and the solves of a perturbed matrix
//! with the factors of the first, one matrix and a batch. The same command runs it; its
//! lines go to the file FASTLCA_BITS_GMRES_OUTPUT_FILE names.
//!
//! The refinement of a mixed-precision solve has a third, `refinement_bits`, on matrices
//! of its own (no file is read): on the matrices above that refinement ends after one or
//! two steps. Its lines go to the file FASTLCA_BITS_REFINEMENT_OUTPUT_FILE names.
#![cfg(feature = "internals")]

mod common;

use fastlca_solver::internals::{BtfLu, BtfSymbolic};
use fastlca_solver::iterative::{GmresPlan, Preconditioner};
use fastlca_solver::{Cache, Csc, Factorization, Options, Precision, SolvedBy, Symbolic};
use fastlca_test_matrices as test_matrices;
use std::sync::Arc;

/// FNV-1a over the bit patterns.
fn hash(x: &[f64]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for v in x {
        h ^= v.to_bits();
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

/// k right-hand sides with five non-zeros each.
fn rhs(n: usize, k: usize) -> Vec<f64> {
    let mut b = vec![0f64; n * k];
    for c in 0..k {
        for q in 0..5 {
            b[c * n + (c * 389 + q * 1009 + 17) % n] = 1.0 + q as f64;
        }
    }
    b
}

/// The same pattern with a third of the values moved by 0.1%.
fn moved(a: &Csc) -> Csc {
    let mut m = a.clone();
    for (p, v) in m.values_mut().iter_mut().enumerate() {
        if p % 3 == 0 {
            *v *= 1.001;
        }
    }
    m
}

fn matrices() -> Vec<(String, Csc)> {
    let mut mats: Vec<(String, Csc)> = vec![
        ("eco4000".into(), common::eco(4000, 7)),
        ("eco3000".into(), common::eco(3000, 81)),
        ("dense400".into(), test_matrices::dense(400, 0.05, 52)),
        ("dense1600".into(), test_matrices::dense(1600, 0.9, 61)),
        ("weak300".into(), common::weak_block(300, 0)),
        ("misaligned3000".into(), common::permuted_rows(&common::eco(3000, 73), 11)),
    ];
    for p in std::env::var("FASTLCA_BITS_MATRICES")
        .unwrap_or_default()
        .split(':')
        .filter(|s| !s.is_empty())
    {
        let path = std::path::Path::new(p);
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        mats.push((name, test_matrices::read_binary(path).unwrap()));
    }
    mats
}

fn factored(opts: Options, a: &Csc) -> Factorization {
    Symbolic::new(a, &opts).unwrap().factor(a).unwrap()
}

// A solve that fails leaves NaN in the columns it failed for: the hash says so, and the
// results of the solves are not looked at here.
#[test]
#[ignore]
fn solution_bits() {
    let mut lines: Vec<String> = Vec::new();
    let mut put = |line: String| {
        println!("BITS {line}");
        lines.push(line);
    };
    // one cache for the run, as a program that keeps one
    let cache = Cache::new();
    for (name, a) in &matrices() {
        let n = a.n();
        let m = moved(a);
        for threads in [1usize, 4] {
            // one pass through the factors as they are (in mixed precision the f32 factors)
            for prec in [Precision::F64, Precision::Mixed] {
                let lu = BtfLu::new(
                    Arc::new(BtfSymbolic::analyze(a, true).unwrap()),
                    1e-13,
                    Some(prec),
                    threads,
                    Default::default(),
                    a.values(),
                );
                for transpose in [false, true] {
                    let mut b = vec![1f64; n];
                    lu.solve_columns(&mut b, 1, transpose, true);
                    put(format!("{name} {prec:?} x{threads} raw t={transpose} {}", hash(&b)));
                }
            }
            for prec in [Precision::F64, Precision::Mixed] {
                for check in [true, false] {
                    let label = format!("{name} {prec:?} x{threads} check={check}");
                    let mut s = factored(Options::new(prec).check(check).threads(threads), a);
                    for transpose in [false, true] {
                        for k in [1usize, 8] {
                            let mut b = rhs(n, k);
                            let _ = common::solve(&s, &mut b, transpose);
                            put(format!("{label} solve t={transpose} k={k} {}", hash(&b)));
                        }
                        // every column checked, and the factors alone
                        let mut b = rhs(n, 8);
                        let _ = if transpose {
                            s.solve_transposed_with_full_check(&mut b)
                        } else {
                            s.solve_with_full_check(&mut b)
                        };
                        put(format!("{label} every t={transpose} k=8 {}", hash(&b)));
                        let mut b = rhs(n, 1);
                        let _ = if transpose {
                            s.solve_transposed_without_check(&mut b)
                        } else {
                            s.solve_without_check(&mut b)
                        };
                        // ("apply": the label of the reference files for this solve)
                        put(format!("{label} apply t={transpose} k=1 {}", hash(&b)));
                    }
                    // new values on the same pattern
                    s.refactor(&m).unwrap();
                    for transpose in [false, true] {
                        let mut b = vec![1f64; n];
                        let _ = common::solve(&s, &mut b, transpose);
                        put(format!("{label} refactor t={transpose} {}", hash(&b)));
                    }
                }
            }
            // f32 factors alone
            let s = factored(Options::new(Precision::F32).threads(threads), a);
            for transpose in [false, true] {
                for k in [1usize, 8] {
                    let mut b = rhs(n, k);
                    let _ = common::solve(&s, &mut b, transpose);
                    put(format!("{name} F32 x{threads} solve t={transpose} k={k} {}", hash(&b)));
                }
            }
            // A transposed mixed-precision solve may switch its factorization to f64
            // factors. A second factorization from the same analysis starts
            // without that; the first keeps it through a refactor.
            let label = format!("{name} Mixed x{threads} second");
            let mut first = factored(Options::new(Precision::Mixed).threads(threads), a);
            let mut b = vec![1f64; n];
            let _ = first.solve_transposed(&mut b);
            put(format!("{label} first t=true {}", hash(&b)));
            let second = first.symbolic().factor(a).unwrap();
            for transpose in [false, true] {
                let mut b = rhs(n, 1);
                let _ = common::solve(&second, &mut b, transpose);
                put(format!("{label} new t={transpose} {}", hash(&b)));
            }
            first.refactor(&m).unwrap();
            for transpose in [false, true] {
                let mut b = rhs(n, 1);
                let _ = common::solve(&first, &mut b, transpose);
                put(format!("{label} first refactored t={transpose} {}", hash(&b)));
            }
        }
        // every solve refined to rounding level
        for prec in [Precision::F64, Precision::Mixed] {
            let s = factored(Options::new(prec).check_tolerance(Options::TIGHT_TOLERANCE), a);
            for transpose in [false, true] {
                for k in [1usize, 8] {
                    let mut b = rhs(n, k);
                    let _ = common::solve(&s, &mut b, transpose);
                    put(format!(
                        "{name} {prec:?} x1 tol=tight solve t={transpose} k={k} {}",
                        hash(&b)
                    ));
                }
            }
        }
        // one-shot solves: the matrix three times, then new values on the same pattern
        for prec in [Precision::F64, Precision::Mixed] {
            for transpose in [false, true] {
                for (step, mat) in [("first", a), ("again", a), ("third", a), ("moved", &m)] {
                    let mut b = rhs(n, 1);
                    let via = match cache
                        .solve_once(mat, &mut b, &Options::new(prec), transpose)
                        .unwrap()
                    {
                        // (the words of the reference files: labels, not names)
                        SolvedBy::Gmres => "Gmres",
                        SolvedBy::Substitution => "Substitution",
                        SolvedBy::NewFactorization => "Factor",
                        SolvedBy::KeptFactors => "Cached",
                        other => panic!("a way the reference files have no label for: {other:?}"),
                    };
                    put(format!("{name} {prec:?} once t={transpose} {step} {via} {}", hash(&b)));
                }
            }
        }
    }
    if let Ok(out) = std::env::var("FASTLCA_BITS_OUTPUT_FILE") {
        std::fs::write(out, lines.join("\n") + "\n").unwrap();
    }
}

/// Every off-diagonal value multiplied by 1 + `amount` · u, u in [-1, 1], the same at each
/// call for a `seed`.
fn moved_by(a: &Csc, amount: f64, seed: u64) -> Csc {
    let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ seed;
    let mut m = a.clone();
    for j in 0..a.n() {
        for p in a.colptr()[j]..a.colptr()[j + 1] {
            if a.rowidx()[p] != j {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                m.values_mut()[p] *= 1.0 + amount * ((state % 2001) as f64 / 1000.0 - 1.0);
            }
        }
    }
    m
}

/// One line for a solve of [`GmresPlan`]: what it reports and the bits of `x`, also when
/// it declined.
fn plan_line(
    plan: &mut GmresPlan,
    a: &Csc,
    b: &[f64],
    restart: usize,
    max_matvecs: usize,
) -> String {
    let mut x = vec![0f64; a.n()];
    let stats = plan.solve(a, b, &mut x, 1e-15, restart, max_matvecs).unwrap();
    format!(
        "restart={restart} max={max_matvecs} matvecs={} converged={} error={:016x} {}",
        stats.matvecs,
        stats.converged,
        stats.backward_error.to_bits(),
        hash(&x)
    )
}

/// One line for [`Factorization::solve_perturbed`] from the start `x`: the solves it took,
/// or None, and the bits of `x`, also when it did not converge.
fn perturbed_line(
    lu: &Factorization,
    m: &Csc,
    b: &[f64],
    mut x: Vec<f64>,
    max_solves: usize,
) -> String {
    match lu.solve_perturbed(m, b, &mut x, 1e-14, max_solves) {
        Ok(used) => format!("max={max_solves} used={used:?} {}", hash(&x)),
        // (a factorization that failed cannot be applied)
        Err(error) => format!("max={max_solves} {error:?}"),
    }
}

/// The lines of one [`Factorization::solve_perturbed_batch`], every draw from the start
/// `x`: the applications of the factors, and per draw whether it converged and the bits of
/// its `x`.
fn batch_lines(
    label: &str,
    lu: &Factorization,
    draws: &[Csc],
    b: &[f64],
    x: &[f64],
    max_solves: usize,
    put: &mut impl FnMut(String),
) {
    let mut xs = vec![x.to_vec(); draws.len()];
    match lu.solve_perturbed_batch(draws, b, &mut xs, 1e-14, max_solves) {
        Ok((applications, done)) => {
            for (d, x) in xs.iter().enumerate() {
                put(format!(
                    "{label} max={max_solves} applications={applications} draw={d} done={} {}",
                    done[d],
                    hash(x)
                ));
            }
        }
        // (a factorization that failed cannot be applied)
        Err(error) => put(format!("{label} max={max_solves} {error:?}")),
    }
}

// The two GMRES of `iterative`, the second for one matrix and for a batch. Each has cases that end inside the first cycle, that
// restart, and that run out of budget; the perturbed solves start from the solution of the
// factorized matrix and from zero, with f64, mixed and f32 factors. A line holds what the
// solve reports besides the hash, so a solve that takes another number of steps shows as
// that.
#[test]
#[ignore]
fn gmres_bits() {
    let mut lines: Vec<String> = Vec::new();
    let mut put = |line: String| {
        println!("BITS {line}");
        lines.push(line);
    };
    for (name, a) in &matrices() {
        let n = a.n();
        let b = rhs(n, 1);
        // GMRES on the loops of the matrix: one cycle, short cycles, and a budget that
        // ends inside a cycle
        for preconditioner in [Preconditioner::Jacobi, Preconditioner::BtfGaussSeidel] {
            for transpose in [false, true] {
                let label = format!("{name} loops {preconditioner:?} t={transpose}");
                let Ok(mut plan) = GmresPlan::new(a, transpose, preconditioner) else {
                    put(format!("{label} no plan"));
                    continue;
                };
                for (restart, max_matvecs) in [(60, 150), (8, 150), (30, 12)] {
                    put(format!("{label} {}", plan_line(&mut plan, a, &b, restart, max_matvecs)));
                }
                put(format!("{label} ones {}", plan_line(&mut plan, a, &vec![1f64; n], 20, 150)));
            }
        }
        // perturbed matrices, from near (a few refinement steps) to far (GMRES cycles)
        let near = moved(a);
        let (mid, far) = (moved_by(a, 0.1, 1), moved_by(a, 0.5, 2));
        for prec in [Precision::F64, Precision::Mixed, Precision::F32] {
            let lu = factored(Options::new(prec), a);
            let mut start = b.clone();
            let _ = lu.solve(&mut start);
            let zero = vec![0f64; n];
            for (distance, m) in [("near", &near), ("mid", &mid), ("far", &far)] {
                let label = format!("{name} {prec:?} perturbed {distance}");
                put(format!(
                    "{label} start=solution {}",
                    perturbed_line(&lu, m, &b, start.clone(), 60)
                ));
                put(format!("{label} start=zero {}", perturbed_line(&lu, m, &b, zero.clone(), 60)));
                put(format!("{label} start=zero {}", perturbed_line(&lu, m, &b, zero.clone(), 5)));
            }
            // a batch whose draws end at different steps: the factorized matrix itself,
            // then nearer to farther
            let draws = [a.clone(), near.clone(), mid.clone(), far.clone()];
            let label = format!("{name} {prec:?} batch");
            batch_lines(&format!("{label} start=solution"), &lu, &draws, &b, &start, 80, &mut put);
            batch_lines(&format!("{label} start=zero"), &lu, &draws, &b, &zero, 80, &mut put);
            batch_lines(&format!("{label} start=zero"), &lu, &draws, &b, &zero, 20, &mut put);
            batch_lines(
                &format!("{label} one start=zero"),
                &lu,
                &draws[3..],
                &b,
                &zero,
                40,
                &mut put,
            );
        }
    }
    // the ends of a cycle that no matrix above reaches: a Krylov space that is complete (a
    // new direction of norm zero) and a matrix that is singular on it (a zero pivot)
    let identity = Csc::from_triplets(2, vec![(0, 0, 1.0), (1, 1, 1.0)]);
    let lu = factored(Options::new(Precision::F64), &identity);
    for (label, diagonal) in [("twice", 2.0), ("zero", 0.0)] {
        let m = Csc::from_triplets(2, vec![(0, 0, diagonal), (1, 1, diagonal)]);
        put(format!(
            "tiny {label} perturbed {}",
            perturbed_line(&lu, &m, &[1.0, 0.0], vec![0.0; 2], 60)
        ));
        for max_solves in [20, 40] {
            batch_lines(
                &format!("tiny {label} batch"),
                &lu,
                &[m.clone(), m.clone()],
                &[1.0, 0.0],
                &[0.0; 2],
                max_solves,
                &mut put,
            );
        }
    }
    // (GMRES on a loop declines on such a matrix: here at its first step and at its second)
    let singular =
        Csc::from_triplets(2, vec![(0, 0, 1.0), (1, 0, -1.0), (0, 1, -1.0), (1, 1, 1.0)]);
    for (label, b) in [("first", [1.0, 1.0]), ("second", [1.0, 0.0])] {
        let mut plan = GmresPlan::new(&singular, false, Preconditioner::Jacobi).unwrap();
        put(format!(
            "tiny singular loops {label} {}",
            plan_line(&mut plan, &singular, &b, 30, 100)
        ));
    }
    if let Ok(out) = std::env::var("FASTLCA_BITS_GMRES_OUTPUT_FILE") {
        std::fs::write(out, lines.join("\n") + "\n").unwrap();
    }
}

/// A block whose f32 factors are a weak preconditioner, so that the refinement of a
/// mixed-precision solve works for many steps: `loops` loops of two processes, joined in
/// a ring by the entry `-link`. In a loop one process takes a unit of the other's product
/// and the other 1 − δ of the first's, so the loop is δ away from singular, with δ from
/// `units` − 0.45 to `units` + 0.45 times 2⁻²⁴, the spacing of the f32 numbers below 1:
/// the f32 factors hold each δ as a whole number of those spacings.
fn near_singular_loops(loops: usize, units: f64, link: f64) -> Csc {
    let n = 2 * loops;
    let mut t = Vec::with_capacity(5 * loops);
    for i in 0..loops {
        let delta = (units + 0.9 * ((i * 37 % 97) as f64 / 97.0 - 0.5)) / (1u64 << 24) as f64;
        t.push((2 * i, 2 * i, 1.0));
        t.push((2 * i + 1, 2 * i + 1, 1.0));
        t.push((2 * i, 2 * i + 1, -1.0));
        t.push((2 * i + 1, 2 * i, -(1.0 - delta)));
        t.push(((2 * i + 2) % n, 2 * i + 1, -link));
    }
    Csc::from_triplets(n, t)
}

// The refinement of a mixed-precision solve (GMRES in f64 with the f32 factors of a block
// as the preconditioner), on matrices chosen for what they make it do: cycles of several
// steps that end at their target, cycles that fill the basis and restart, solves that use
// every cycle they may, solves that stop improving and are accepted, and solves where the
// refinement gives up, which the f64 factors then answer (one of them at the second
// column of a batch). A solve does not report what its refinement did, so a line holds
// the hash alone. Each line has a factorization of its own: the refinement steps of a
// factorization add up, and past a count it makes f64 factors and refines no more.
#[test]
#[ignore]
fn refinement_bits() {
    let mut lines: Vec<String> = Vec::new();
    let mut put = |line: String| {
        println!("BITS {line}");
        lines.push(line);
    };
    for (loops, units, link) in [
        (40, 4.0, 1e-8),
        (40, 1.0, 1e-8),
        (40, 1.0, 1e-12),
        (40, 2.0, 3e-7),
        (40, 1.0, 3e-7),
        (48, 1.0, 1e-7),
    ] {
        let a = near_singular_loops(loops, units, link);
        let n = a.n();
        for transpose in [false, true] {
            for (demand, mut x) in
                [("five k=1", rhs(n, 1)), ("five k=3", rhs(n, 3)), ("ones k=1", vec![1f64; n])]
            {
                let lu = factored(Options::new(Precision::Mixed), &a);
                let _ = common::solve(&lu, &mut x, transpose);
                put(format!(
                    "loops={loops} units={units} link={link:e} refinement t={transpose} {demand} {}",
                    hash(&x)
                ));
            }
        }
    }
    if let Ok(out) = std::env::var("FASTLCA_BITS_REFINEMENT_OUTPUT_FILE") {
        std::fs::write(out, lines.join("\n") + "\n").unwrap();
    }
}
