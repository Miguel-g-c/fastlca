# fastlca

Life cycle assessment (LCA) calculations on the `fastlca-solver` sparse LU: impact
intensities (every number an upstream tree or a Sankey diagram reads), sensitivities of a
score to every exchange, and Monte Carlo over the uncertain exchanges.

Like the solver, it is specialized for LCA technology matrices and input-output
matrices. The solver is re-exported as `fastlca::solver`.

## Usage

```rust
use fastlca::solver::{Csc, Options, Precision, Symbolic};
use fastlca::{impact_intensities, CharacterizedInterventions};

fn main() -> Result<(), fastlca::Error> {
    // Per run, process 0 makes 2 of product 0 from 1 of product 1 and 4 of product 2;
    // process 1 makes 1 of product 1 from 0.5 of product 2; process 2 makes 4 of
    // product 2 from 1 of product 3; process 3 makes 1 of product 3.
    let a = Csc::from_triplets(4, vec![(0, 0, 2.0), (1, 0, -1.0), (2, 0, -4.0), (1, 1, 1.0), (2, 1, -0.5), (2, 2, 4.0), (3, 2, -1.0), (3, 3, 1.0)]);
    // one indicator: the characterized emissions of one run of each process
    let imp = CharacterizedInterventions::new(1, vec![13.0, 2.5, 2.0, 2.0])?;

    let lu = Symbolic::new(&a, &Options::new(Precision::F64))?.factor(&a)?;
    let lam = impact_intensities(&lu, &imp)?; // the impact of one unit of each product
    for (l, want) in lam.iter().zip([10.0, 3.0, 1.0, 2.0]) {
        assert!((l - want).abs() < 1e-12);
    }

    // the impact of a demand of 6 of product 0
    let score: f64 = lam.iter().zip([6.0, 0.0, 0.0, 0.0]).map(|(l, f)| l * f).sum();
    assert!((score - 60.0).abs() < 1e-10);
    Ok(())
}
```

## Requirements

Rust 1.89 or later, and a BLAS with LAPACK
([BLAS.md](https://github.com/Miguel-g-c/fastlca/blob/main/crates/solver/BLAS.md)). The
`Options` of the analysis decide how solves are checked, here as in the solver.

License: MPL-2.0.
