//! What can go wrong, as a value the caller gets back.

/// Why a matrix was refused or a solve did not give its answer.
///
/// What `b` holds after a solve that returns an error is said per variant. No solve
/// returns numbers that failed the check as if they were a solution. The functions of
/// [`iterative`](crate::iterative) check their inputs before they compute anything:
/// an error found there leaves `b` and `x` untouched. An error that the preconditioner
/// of a perturbed solve returns midway leaves `x` unspecified.
///
/// ```
/// use fastlca_solver::{Csc, Error, Options, Precision, Symbolic};
///
/// # fn main() -> Result<(), Error> {
/// // two equal columns: a singular matrix
/// let a = Csc::from_triplets(2, vec![(0, 0, 1.0), (1, 0, 1.0), (0, 1, 1.0), (1, 1, 1.0)]);
/// let sym = Symbolic::new(&a, &Options::new(Precision::F64))?;
/// match sym.factor(&a) {
///     Err(Error::Singular(why)) => assert!(!why.is_empty()),
///     other => panic!("expected Singular, got {:?}", other.err()),
/// }
///
/// // three values for a matrix of two rows
/// let b = Csc::from_triplets(2, vec![(0, 0, 1.0), (1, 1, 1.0)]);
/// let lu = Symbolic::new(&b, &Options::new(Precision::F64))?.factor(&b)?;
/// match lu.solve(&mut [1.0, 2.0, 3.0]) {
///     Err(Error::DimensionMismatch { expected, got, .. }) => assert_eq!((expected, got), (2, 3)),
///     other => panic!("expected DimensionMismatch, got {other:?}"),
/// }
/// # Ok(())
/// # }
/// ```
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum Error {
    /// The arrays given to [`Csc::new`](crate::Csc::new) are not a square matrix in
    /// compressed columns (the message says what is wrong with them), or a matrix is
    /// beyond the sizes the analysis can index ([`Symbolic::new`](crate::Symbolic::new)) or
    /// GMRES can ([`GmresPlan::new`](crate::iterative::GmresPlan::new)).
    Malformed(String),
    /// A matrix given to `factor` or `refactor` has another sparsity pattern than the
    /// analyzed one, `refactor_values` got another number of values, or a matrix given to
    /// [`GmresPlan::solve`](crate::iterative::GmresPlan::solve) has another pattern than
    /// the plan's, or `solve_values` got another number of values.
    PatternMismatch,
    /// The matrix has no usable pivot: it is singular, as far as the factorization can
    /// tell. Reported when it is factorized.
    Singular(String),
    /// The matrix has a NaN or infinite entry. Reported when it is factorized or solved
    /// by [`GmresPlan::solve`](crate::iterative::GmresPlan::solve).
    NonFiniteMatrix,
    /// The right-hand side has a NaN or infinite value, first in this column. After a
    /// solve of a factorization or of a cache, all of `b` is NaN.
    #[non_exhaustive]
    NonFiniteRhs {
        /// The first column with a NaN or an infinity.
        column: usize,
    },
    /// A column could not be refined to the tolerance, neither with the factorization nor
    /// after a matching or with pivoting: the matrix is singular or too ill-conditioned.
    /// `column` is the first that failed and `backward_error` its componentwise backward
    /// error.
    /// `b` holds NaN in every column that failed and the solution in the others.
    #[non_exhaustive]
    AccuracyNotReached {
        /// The first column that failed.
        column: usize,
        /// The componentwise backward error of that column.
        backward_error: f64,
    },
    /// The right-hand side does not hold a whole number of columns of the matrix: it
    /// holds `got` values, and `expected` is the number of rows (of one column, whatever
    /// the number of columns). `b` is untouched. The functions of
    /// [`iterative`](crate::iterative) report the same for a vector that does not hold
    /// one column (`b`, the starting point `x`), a matrix of a batch with other rows
    /// than the first, and a batch with another count of starting points than of
    /// matrices (`expected` is then the count of matrices).
    #[non_exhaustive]
    DimensionMismatch {
        /// What the call needed: the number of rows (the count of matrices for a batch).
        expected: usize,
        /// What it was given: the number of values (the count of starting points).
        got: usize,
    },
    /// The matrix given to [`GmresPlan::new`](crate::iterative::GmresPlan::new) stores no
    /// entry on the diagonal of this column (the first such). GMRES is preconditioned by
    /// the diagonal; [`Cache::solve_once`](crate::Cache::solve_once) factorizes such a
    /// matrix instead.
    #[non_exhaustive]
    MissingDiagonal {
        /// The first column with no entry on the diagonal.
        column: usize,
    },
}

/// The message of `Error::NonFiniteMatrix`, and the reason a factorization gives when it
/// meets a NaN or an infinite entry: the check tells that case from a singular matrix by
/// this text.
pub(crate) const NON_FINITE: &str = "non-finite entry in the matrix";

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Malformed(why) | Error::Singular(why) => f.write_str(why),
            Error::PatternMismatch => f.write_str("not the sparsity pattern that was analyzed"),
            Error::NonFiniteMatrix => f.write_str(NON_FINITE),
            Error::NonFiniteRhs { column } => {
                write!(f, "non-finite value in the right-hand side (column {column})")
            }
            Error::AccuracyNotReached { column, backward_error } => write!(
                f,
                "singular or too ill-conditioned matrix: componentwise backward error {backward_error:.1e} after refinement and pivoting (column {column})"
            ),
            Error::DimensionMismatch { expected, got } => {
                write!(f, "the sizes do not agree: {got} given where {expected} are needed")
            }
            Error::MissingDiagonal { column } => write!(
                f,
                "no entry on the diagonal of column {column}: GMRES needs one in every column"
            ),
        }
    }
}

impl std::error::Error for Error {}
