//! `platform::disable_blas_thread_control`, in a process of its own: the choice is made
//! once per process. On macOS there is nothing to control, so this test only has teeth on
//! Linux and Windows builds with OpenBLAS, MKL or BLIS.
#![cfg(feature = "internals")]

use fastlca_solver::internals::blas_threads;
use fastlca_solver::{Options, Precision, Symbolic, platform};

#[test]
fn a_program_that_asks_first_keeps_its_blas_threads() {
    assert!(platform::disable_blas_thread_control(), "asked before any factorization");
    assert_eq!(blas_threads::control_interface(), "none");
    // a factorization on two threads and a batch of solves: with the control they set
    // the thread count of the BLAS and restore it; without it they never look
    let before = blas_threads::current_threads();
    let a = fastlca_test_matrices::eco(600, 3, &fastlca_test_matrices::EcoParams::default());
    let lu = Symbolic::new(&a, &Options::new(Precision::F64).threads(2))
        .and_then(|sym| sym.factor(&a))
        .unwrap();
    let mut b = vec![1.0; 8 * a.n()];
    lu.solve(&mut b).unwrap();
    assert_eq!(blas_threads::current_threads(), before);
    assert_eq!(blas_threads::control_interface(), "none");
    assert!(platform::disable_blas_thread_control(), "asking again changes nothing");
}
