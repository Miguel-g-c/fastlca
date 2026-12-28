//! The thread count belongs to each factorization: factorizations with different counts,
//! made and used at the same time, give the bits each gives alone.
//!
//! What this pins: a split that read a count shared by the process would give one
//! factorization the other's split, and other bits. What it does not pin: a shared count
//! that reaches only the stripes of the assembly (no change in bits) or the thread count
//! of the BLAS, which the solver does not set on macOS. One matrix and one precision: the
//! split it guards is the same in every precision.

mod common;

use fastlca_solver::{Csc, Options, Precision, Symbolic};

/// The bits of what a factorization of `a` with `threads` threads answers: one column and
/// a batch of 1024 (split over the threads when there are several), forward and
/// transposed, before and after a refactor with other values.
fn answers(a: &Csc, prec: Precision, threads: usize) -> Vec<Vec<u64>> {
    let n = a.n();
    let mut moved = a.clone();
    moved.values_mut().iter_mut().step_by(3).for_each(|v| *v *= 1.001);
    let sym = Symbolic::new(a, &Options::new(prec).threads(threads)).unwrap();
    let mut lu = sym.factor(a).unwrap();
    let mut out = Vec::new();
    for round in 0..2 {
        if round == 1 {
            lu.refactor(&moved).unwrap();
        }
        for transpose in [false, true] {
            for k in [1usize, 1024] {
                let mut b: Vec<f64> =
                    (0..n * k).map(|i| if i % 97 == (i / n) % 97 { 1.0 } else { 0.0 }).collect();
                common::solve(&lu, &mut b, transpose).unwrap();
                out.push(b.iter().map(|v| v.to_bits()).collect());
            }
        }
    }
    out
}

/// A supply chain around a cyclic core, whose factorization with 4 threads splits the
/// elimination tree.
#[test]
fn factorizations_with_one_and_four_threads_at_once_give_the_bits_of_each_alone() {
    let a = common::eco(4000, 7);
    let prec = Precision::F64;
    let alone = [answers(&a, prec, 1), answers(&a, prec, 4)];
    let side_by_side: Vec<Vec<Vec<Vec<u64>>>> = std::thread::scope(|s| {
        let runs: Vec<_> = [1usize, 4]
            .map(|t| {
                s.spawn({
                    let a = &a;
                    move || (0..3).map(|_| answers(a, prec, t)).collect::<Vec<_>>()
                })
            })
            .into_iter()
            .collect();
        runs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (t, runs) in side_by_side.iter().enumerate() {
        for run in runs {
            assert!(
                run == &alone[t],
                "with {} threads beside the other count, other bits than alone",
                [1, 4][t]
            );
        }
    }
}
