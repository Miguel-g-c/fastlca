//! The matrices of the ignored probes.

use fastlca_solver::Csc;
use fastlca_test_matrices as test_matrices;

/// The files (`.csc`) that `FASTLCA_PROBE_MATRICES` names, separated by `:`, each with its
/// path. Without the variable, a synthetic matrix of 4,000 processes.
pub fn probe_matrices() -> Vec<(String, Csc)> {
    let paths = std::env::var("FASTLCA_PROBE_MATRICES").unwrap_or_default();
    if paths.is_empty() {
        let a = test_matrices::eco(4000, 7, &test_matrices::EcoParams::default());
        return vec![("eco(4000)".into(), a)];
    }
    paths
        .split(':')
        .map(|p| (p.to_string(), test_matrices::read_binary(std::path::Path::new(p)).unwrap()))
        .collect()
}
