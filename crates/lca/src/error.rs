//! What can go wrong in a calculation.

/// Why a calculation could not be made.
///
/// ```
/// use fastlca::solver::{Csc, Options, Precision, Symbolic};
/// use fastlca::{CharacterizedInterventions, Error, impact_intensities};
///
/// # fn main() -> Result<(), Error> {
/// let a = Csc::from_triplets(2, vec![(0, 0, 2.0), (1, 0, -1.0), (1, 1, 1.0)]);
/// let lu = Symbolic::new(&a, &Options::new(Precision::F64))?.factor(&a)?;
///
/// // the impacts of three processes, for a matrix of two
/// let imp = CharacterizedInterventions::new(1, vec![1.0, 3.0, 5.0])?;
/// match impact_intensities(&lu, &imp) {
///     Err(Error::InvalidInput(why)) => assert!(why.contains("3 processes")),
///     other => panic!("expected InvalidInput, got {other:?}"),
/// }
/// # Ok(())
/// # }
/// ```
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum Error {
    /// An input does not fit the matrix or the other inputs: another length, an indicator or
    /// a position that is not there, a value that is not finite. The message says which.
    InvalidInput(String),
    /// An error of the solver: a singular matrix, a factorization or an analysis of another
    /// pattern, an accuracy that was not reached.
    Solver(fastlca_solver::Error),
}

impl From<fastlca_solver::Error> for Error {
    fn from(why: fastlca_solver::Error) -> Self {
        Error::Solver(why)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::InvalidInput(why) => f.write_str(why),
            Error::Solver(why) => why.fmt(f),
        }
    }
}

// (no `source`: the message of the solver's error is already the message of this one)
impl std::error::Error for Error {}
