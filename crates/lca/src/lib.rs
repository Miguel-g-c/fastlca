//! fastLCA: life cycle assessment calculations on the fastLCA solver.
//!
//! * [`impact_intensities`]: the impact of one unit of every product, for q indicators,
//!   from q transpose solves: every number an upstream tree or a Sankey diagram reads.
//! * [`score_gradient`]: the sensitivity of a score to every exchange, from two solves.
//! * [`monte_carlo`]: Monte Carlo over the uncertain exchanges ([`Lognormal`]), without a
//!   factorization per draw.
//!
//! The solver is re-exported as [`solver`]: one dependency is enough.
//!
//! ```
//! use fastlca::solver::{Csc, Options, Precision, Symbolic};
//! use fastlca::{impact_intensities, CharacterizedInterventions};
//!
//! fn main() -> Result<(), fastlca::Error> {
//!     // Per run, process 0 makes 2 of product 0 from 1 of product 1 and 4 of product 2;
//!     // process 1 makes 1 of product 1 from 0.5 of product 2; process 2 makes 4 of
//!     // product 2 from 1 of product 3; process 3 makes 1 of product 3.
//!     let a = Csc::from_triplets(4, vec![(0, 0, 2.0), (1, 0, -1.0), (2, 0, -4.0), (1, 1, 1.0), (2, 1, -0.5), (2, 2, 4.0), (3, 2, -1.0), (3, 3, 1.0)]);
//!     // one indicator: the characterized emissions of one run of each process
//!     let imp = CharacterizedInterventions::new(1, vec![13.0, 2.5, 2.0, 2.0])?;
//!
//!     let lu = Symbolic::new(&a, &Options::new(Precision::F64))?.factor(&a)?;
//!     let intensities = impact_intensities(&lu, &imp)?; // the impact of one unit of each product
//!     for (l, want) in intensities.iter().zip([10.0, 3.0, 1.0, 2.0]) {
//!         assert!((l - want).abs() < 1e-12);
//!     }
//!
//!     // the impact of a demand of 6 of product 0
//!     let score: f64 = intensities.iter().zip([6.0, 0.0, 0.0, 0.0]).map(|(l, f)| l * f).sum();
//!     assert!((score - 60.0).abs() < 1e-10);
//!     Ok(())
//! }
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod error;
mod impacts;
mod monte_carlo;

pub use error::Error;
pub use fastlca_solver as solver;
pub use impacts::{CharacterizedInterventions, impact_intensities, score_gradient};
pub use monte_carlo::{Lognormal, MonteCarloStats, monte_carlo, monte_carlo_draw_seed};

// The example of the README, compiled and run as a doc test.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
