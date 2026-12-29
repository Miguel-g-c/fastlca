# Changelog

The Rust crates and the Python package share one version number. While it is 0.x, a new minor
version can change the interface.

## Unreleased

- The Python package needs Python 3.10 or later, and numpy 1.21.3 or later.

## 0.1.0 (2026-12-29)

The first release:

- `fastlca-solver`: a sparse LU for the matrices of life cycle assessment and input-output
  analysis, with factors in double, mixed or single precision. Solves are checked against the
  matrix. `Cache` keeps the factors between calls, and `GmresPlan` solves perturbed matrices
  without a new factorization.
- `fastlca`: impact intensities, sensitivities and Monte Carlo on that solver. Monte Carlo
  counts the draws that fail and says why.
- The Python package `fastlca`: the solver and Monte Carlo for `scipy.sparse` matrices.

Two unofficial integrations are for tests and benchmarks: `integrations/brightway` and
`integrations/openlca`.
