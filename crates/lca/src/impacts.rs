//! Impact intensities and sensitivities.
//!
//! An upstream tree (and a Sankey diagram) needs the total impact of one unit of a
//! process for every child of an expanded node; with a factorization this is one solve
//! `A x = e_j` per distinct process, i.e. thousands of solves for a deep tree. All of
//! those numbers are entries of the intensity matrix Λ = C·B·A⁻¹ (q × n), which q
//! *transpose* solves give at once: Λᵀ = A⁻ᵀ (C·B)ᵀ. After that, every tree node costs
//! O(1): [`impact_intensities`] gives every number an upstream tree reads.

use crate::Error;
use fastlca_solver::{Csc, Factorization};

/// The characterized interventions C·B: for each process, the characterized direct
/// interventions (emissions, resource uses) of one unit of its activity, one value per
/// impact indicator. B holds the direct interventions of each process per unit of its
/// activity, and C characterizes them, so entry (c, j) of C·B is what process j adds to
/// indicator c in one run.
///
/// Dense, the values of one process after the other: with q indicators, those of
/// process j are `values()[j * q..(j + 1) * q]`, and indicator c of process j is
/// `values()[j * q + c]`. The processes are the columns of A, in the same order.
///
/// ```
/// use fastlca::CharacterizedInterventions;
///
/// // two indicators, three processes
/// let cb = CharacterizedInterventions::new(2, vec![1.0, 0.0, 3.0, 5.0, 0.5, 0.25]).unwrap();
/// assert_eq!((cb.indicators(), cb.processes()), (2, 3));
/// // indicator 1 of process 2
/// assert_eq!(cb.values()[2 * 2 + 1], 0.25);
/// ```
#[derive(Clone, Debug)]
pub struct CharacterizedInterventions {
    indicators: usize,
    processes: usize,
    values: Vec<f64>,
}

impl CharacterizedInterventions {
    /// The values of `indicators` indicators per process, process after process (see the
    /// type). The number of processes is `values.len() / indicators`. A length that is
    /// not a multiple of `indicators`, and values with 0 indicators, are
    /// [`Error::InvalidInput`].
    pub fn new(indicators: usize, values: Vec<f64>) -> Result<Self, Error> {
        let processes = match (indicators, values.len()) {
            (0, 0) => 0,
            (0, len) => {
                return Err(Error::InvalidInput(format!(
                    "characterized interventions of {} for 0 indicators",
                    count(len, "value")
                )));
            }
            (q, len) if len % q != 0 => {
                return Err(Error::InvalidInput(format!(
                    "characterized interventions of {} are not a whole number of processes of {}",
                    count(len, "value"),
                    count(q, "indicator")
                )));
            }
            (q, len) => len / q,
        };
        Ok(CharacterizedInterventions { indicators, processes, values })
    }

    /// The number of impact indicators.
    pub fn indicators(&self) -> usize {
        self.indicators
    }

    /// The number of processes, the columns of A.
    pub fn processes(&self) -> usize {
        self.processes
    }

    /// The values, process after process (see the type).
    pub fn values(&self) -> &[f64] {
        &self.values
    }
}

/// The impact of one unit of each product, for every indicator (Λ = C·B·A⁻¹), from q
/// transposed solves in one block with the factorization of A.
///
/// Λ is q × n, returned product after product: the q values of product j are
/// `[j * q..(j + 1) * q]`, and indicator c of product j is at `j * q + c` (the layout of
/// [`CharacterizedInterventions`]).
///
/// The check of the solver looks at a sample of a batch: with more than four indicators, at
/// the first and at one in 16, and on an input-output table at fewer (see
/// `Factorization::solve`). With a tolerance below the default (`Options::check_tolerance`)
/// it looks at every indicator.
///
/// # Errors
///
/// [`Error::InvalidInput`] when `interventions` has another number of processes than the
/// matrix of `factorization` has columns; otherwise an error of the solve.
///
/// ```
/// use fastlca::solver::{Csc, Options, Precision, Symbolic};
/// use fastlca::{impact_intensities, CharacterizedInterventions};
///
/// # fn main() -> Result<(), fastlca::Error> {
/// // process 0 makes 2 of product 0 from 1 of product 1; process 1 makes 1 of product 1
/// let a = Csc::from_triplets(2, vec![(0, 0, 2.0), (1, 0, -1.0), (1, 1, 1.0)]);
/// // two indicators: the two values of process 0, then the two of process 1
/// let imp = CharacterizedInterventions::new(2, vec![1.0, 0.0, 3.0, 5.0])?;
/// let lu = Symbolic::new(&a, &Options::new(Precision::F64))?.factor(&a)?;
///
/// let intensities = impact_intensities(&lu, &imp)?;
/// // one unit of product 0 takes half a run of each process; product 1, one run of process 1
/// let want = [2.0, 2.5, 3.0, 5.0];
/// assert!(intensities.iter().zip(want).all(|(l, w)| (l - w).abs() < 1e-12));
/// # Ok(())
/// # }
/// ```
pub fn impact_intensities(
    factorization: &Factorization,
    interventions: &CharacterizedInterventions,
) -> Result<Vec<f64>, Error> {
    processes_fit(factorization, interventions)?;
    let (n, q) = (factorization.n(), interventions.indicators);
    let mut blk = vec![0f64; n * q];
    for j in 0..n {
        for c in 0..q {
            blk[c * n + j] = interventions.values[j * q + c];
        }
    }
    factorization.solve_transposed(&mut blk)?;
    let mut intensities = vec![0f64; n * q];
    for c in 0..q {
        for j in 0..n {
            intensities[j * q + c] = blk[c * n + j];
        }
    }
    Ok(intensities)
}

/// Adjoint (reverse-mode, "backprop") sensitivities of one impact score
/// h = c_k · B · A⁻¹ f with respect to *every* technosphere coefficient:
///   ∂h/∂a_ij = −λ_i · s_j,  with  s = A⁻¹ f  and  λ = A⁻ᵀ (C·B)ᵀ_k.
/// Two solves instead of one perturbed calculation per coefficient. Returns the
/// gradient aligned with `a.values()`, and the score.
///
/// `factorization` is the factorization of `a`, and `demand` holds one value per product.
///
/// # Errors
///
/// The solver's `PatternMismatch` when `a` has another pattern than the matrix
/// `factorization` was made from. [`Error::InvalidInput`] when `interventions` has another
/// number of processes than `a` has columns, when it has no indicator `indicator`, and
/// when `demand` does not hold one value per row of `a`. Otherwise an error of a solve.
///
/// ```
/// use fastlca::solver::{Csc, Options, Precision, Symbolic};
/// use fastlca::{score_gradient, CharacterizedInterventions};
///
/// # fn main() -> Result<(), fastlca::Error> {
/// // A = [ 2.0  0.0 ]
/// //     [-1.0  1.0 ], one indicator: 1.0 per run of process 0, 3.0 per run of process 1
/// let a = Csc::from_triplets(2, vec![(0, 0, 2.0), (1, 0, -1.0), (1, 1, 1.0)]);
/// let imp = CharacterizedInterventions::new(1, vec![1.0, 3.0])?;
/// let lu = Symbolic::new(&a, &Options::new(Precision::F64))?.factor(&a)?;
///
/// // a demand of 2 of product 0: s = (1, 1), λ = (2, 3), h = 4
/// let (g, score) = score_gradient(&a, &lu, &imp, &[2.0, 0.0], 0)?;
/// assert!((score - 4.0).abs() < 1e-12);
/// // ∂h/∂a_ij = −λ_i s_j for the entries (0, 0), (1, 0) and (1, 1)
/// let want = [-2.0, -3.0, -3.0];
/// assert!(g.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-12));
/// # Ok(())
/// # }
/// ```
pub fn score_gradient(
    a: &Csc,
    factorization: &Factorization,
    interventions: &CharacterizedInterventions,
    demand: &[f64],
    indicator: usize,
) -> Result<(Vec<f64>, f64), Error> {
    if !factorization.symbolic().same_pattern(a) {
        return Err(fastlca_solver::Error::PatternMismatch.into());
    }
    processes_fit(factorization, interventions)?;
    if indicator >= interventions.indicators {
        return Err(Error::InvalidInput(format!(
            "indicator {indicator} of characterized interventions with {}",
            count(interventions.indicators, "indicator")
        )));
    }
    if demand.len() != a.n() {
        return Err(Error::InvalidInput(format!(
            "a demand of {} for a matrix of {}",
            count(demand.len(), "value"),
            count(a.n(), "row")
        )));
    }
    let (n, colptr, rowidx) = (a.n(), a.colptr(), a.rowidx());
    let mut supply = demand.to_vec();
    factorization.solve(&mut supply)?;
    let mut intensities: Vec<f64> =
        (0..n).map(|j| interventions.values[j * interventions.indicators + indicator]).collect();
    let score: f64 = intensities.iter().zip(&supply).map(|(c, x)| c * x).sum();
    factorization.solve_transposed(&mut intensities)?;
    let mut g = vec![0f64; a.nnz()];
    for j in 0..n {
        for p in colptr[j]..colptr[j + 1] {
            g[p] = -intensities[rowidx[p]] * supply[j];
        }
    }
    Ok((g, score))
}

/// `Error::InvalidInput` unless `interventions` has one process per column of the matrix of
/// `factorization`.
fn processes_fit(
    factorization: &Factorization,
    interventions: &CharacterizedInterventions,
) -> Result<(), Error> {
    match (interventions.processes, factorization.n()) {
        (p, n) if p != n => Err(Error::InvalidInput(format!(
            "characterized interventions of {} for a matrix of {}",
            count(p, "process"),
            count(n, "column")
        ))),
        _ => Ok(()),
    }
}

/// "1 value", "2 values", "3 processes": a count and its noun, for the messages.
pub(crate) fn count(n: usize, noun: &str) -> String {
    match (n, noun.ends_with('s')) {
        (1, _) => format!("1 {noun}"),
        (_, true) => format!("{n} {noun}es"),
        _ => format!("{n} {noun}s"),
    }
}
