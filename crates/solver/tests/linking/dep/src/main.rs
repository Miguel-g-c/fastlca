// Solves a 2 x 2 system and says which thread control of the BLAS the solver found.
use fastlca_solver::internals::blas_threads;
use fastlca_solver::{Csc, Options, Precision, Symbolic};

fn main() {
    let a = Csc::from_triplets(2, vec![(0, 0, 1.0), (1, 0, -0.2), (0, 1, -0.5), (1, 1, 1.0)]);
    let lu = Symbolic::new(&a, &Options::new(Precision::F64)).unwrap().factor(&a).unwrap();
    let mut x = vec![1.0, 0.0];
    lu.solve(&mut x).unwrap();
    assert!((x[0] - 1.0 / 0.9).abs() < 1e-12 && (x[1] - 0.2 / 0.9).abs() < 1e-12);
    println!("solved; blas control {}, threads {}", blas_threads::control_interface(), blas_threads::current_threads().unwrap_or(0));
}
