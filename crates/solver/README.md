# fastlca-solver

Sparse LU for the technology matrices of life cycle assessment (LCA). It sorts the
supply chain into block triangular form, factorizes only the cyclic core (multifrontal
LU, in f64 or with f32 factors corrected in f64) and checks its solves.

It is specialized for LCA technology matrices and input-output matrices, not a general
sparse solver. The dense work goes to a BLAS and LAPACK.

## Usage

```rust
use fastlca_solver::{Csc, Options, Precision, Symbolic};

fn main() -> Result<(), fastlca_solver::Error> {
    // two processes that use each other's product:  A = [ 1.0  -0.5 ]
    //                                                    [-0.2   1.0 ]
    let a = Csc::from_triplets(2, vec![(0, 0, 1.0), (1, 0, -0.2), (0, 1, -0.5), (1, 1, 1.0)]);

    let sym = Symbolic::new(&a, &Options::new(Precision::F64))?; // once per sparsity pattern
    let lu = sym.factor(&a)?; // once per set of values
    let mut x = vec![1.0, 0.0]; // the demand: one unit of the first product
    lu.solve(&mut x)?; // once per right-hand side, in place
    assert!((x[0] - 1.0 / 0.9).abs() < 1e-12 && (x[1] - 0.2 / 0.9).abs() < 1e-12);
    Ok(())
}
```

It needs Rust 1.89 or later.

## Linking a BLAS

The crate does not contain a BLAS: its build script links one.

- macOS: Accelerate, nothing to install.
- Debian and Ubuntu: `sudo apt install libopenblas-dev`.
- Fedora: `sudo dnf install openblas-devel`, and build with `FASTLCA_BLAS_LIBS=openblasp`
  (Fedora's `libopenblas.so` is the serial OpenBLAS).
- Windows: the OpenBLAS release archive, `FASTLCA_BLAS_DIR=<archive>\lib`, and
  `<archive>\bin` on `PATH` when the program runs.

[BLAS.md](BLAS.md) has the other libraries (MKL, BLIS, one that your program links), the
variables, and what to do when a library is not found.

## Checks

By default the solver verifies its solves and refuses a NaN or an infinity in a matrix or
a right-hand side. `Options::check` and `Options::check_finite` turn these two off, which
makes solves faster. `Options::TIGHT_TOLERANCE` refines every solve to rounding level, which
is slower and more accurate. Sizes, patterns and singularity are always checked.

## Cargo features

A program that uses the solver needs neither. Both are off by default, for benchmarks and for the
crate's own tests, and can change in any version.

| feature | what it opens |
|---|---|
| `internals` | the module `fastlca_solver::internals` (the kernels, the ordering, the factorization without its check) and `Tuning`, the thresholds of the factorization |
| `profile` | the module `fastlca_solver::profile`: the time of each stage of a factorization |

```toml
fastlca-solver = { version = "0.1", features = ["internals"] }
```

## License

MPL-2.0. The AMD ordering in `src/amd.rs` is a port of SuiteSparse AMD and keeps its BSD
3-clause notice.
