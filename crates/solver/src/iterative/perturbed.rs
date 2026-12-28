//! GMRES preconditioned by the factorization of a nearby matrix. A Monte Carlo draw or a
//! parameter change keeps the sparsity pattern and moves the values a little, so the
//! factors of an earlier matrix are a preconditioner good enough to skip a new
//! factorization.
//!
//! The iteration here is not the GMRES of the parent module, the one on the loops of a
//! matrix, because the costs are opposite. There the preconditioner is cheap and the
//! products are many: that loop is built around the orthogonalization of a long basis and
//! around giving up early. Here every iteration is a full solve with the factors, nearly
//! exact, and a handful is enough: the solves are the work. So this one counts the
//! solves, keeps a short basis, and keeps the preconditioned vectors beside it, twice the
//! memory so that a cycle ends without one more solve. Only the small least-squares
//! problem of a cycle is the same in both, and shared (`crate::least_squares`).
//!
//! One matrix and a batch run the same iteration, `PerturbedSolve`: the state of one
//! solve, which stops wherever it needs the preconditioner. For one matrix the caller
//! applies it to that vector and goes on. A batch collects the vectors of all its solves
//! and applies it to them at once, which reads the factors one time for the whole batch.
//! Each solve of a batch decides for itself what its next step is and when it ends.

use crate::error::Error;
use crate::least_squares::LeastSquares;
use crate::matrix::{Csc, all_finite, power_of_two_scale};
use crate::multifrontal::dot;
use std::borrow::Cow;

/// Krylov vectors kept between restarts.
const RESTART: usize = 20;

/// Plain refinement steps go on while each divides the error by at least this much.
const REFINE_RATE: f64 = 4.0;

/// `Error::DimensionMismatch` unless `v` holds n values.
fn same_length(n: usize, v: &[f64]) -> Result<(), Error> {
    if v.len() == n { Ok(()) } else { Err(Error::DimensionMismatch { expected: n, got: v.len() }) }
}

/// The rest of step k of a cycle after the product `w` = A M⁻¹ v_k: orthogonalizes `w`
/// against the basis `v` = v_0 … v_k (modified Gram–Schmidt) and takes the coefficients
/// into the least-squares problem as its column k. Returns the norm of what is left in
/// `w`: the next vector of the basis, before it is normalized.
fn orthogonalize(w: &mut [f64], v: &[Vec<f64>], least_squares: &mut LeastSquares) -> f64 {
    let k = v.len() - 1;
    let h_column = least_squares.column_mut(k);
    for (i, vi) in v.iter().enumerate() {
        let hik = dot(w, vi);
        h_column[i] = hik;
        w.iter_mut().zip(vi).for_each(|(wq, vq)| *wq -= hik * vq);
    }
    let hn = dot(w, w).sqrt();
    h_column[k + 1] = hn;
    least_squares.rotate_column(k);
    hn
}

/// The end of a cycle of `z.len()` steps: moves `x` by the combination of the
/// preconditioned vectors `z`, z_j = M⁻¹ v_j, that leaves the smallest residual.
fn update_iterate(x: &mut [f64], z: &[Vec<f64>], least_squares: &LeastSquares) {
    let mut y = [0f64; RESTART];
    let y = &mut y[..z.len()];
    least_squares.solve(y);
    for (yj, zj) in y.iter().zip(z) {
        x.iter_mut().zip(zj).for_each(|(xq, zq)| *xq += yj * zq);
    }
}

/// Whether `b` and the matrices are finite: [`Error::NonFiniteRhs`] (column 0), else
/// [`Error::NonFiniteMatrix`].
fn finite_input(matrices: &[Csc], b: &[f64]) -> Result<(), Error> {
    if !all_finite(b) {
        return Err(Error::NonFiniteRhs { column: 0 });
    }
    if !matrices.iter().all(|a| all_finite(&a.values)) {
        return Err(Error::NonFiniteMatrix);
    }
    Ok(())
}

/// Whether a vector of this norm can be the next one of a basis: not when it is zero (the
/// basis is complete) or when its squares left the range of f64.
fn is_direction(norm: f64) -> bool {
    norm > 0.0 && norm.is_finite()
}

/// Where a [`PerturbedSolve`] stands.
#[derive(Clone, Copy, PartialEq)]
enum Phase {
    /// The preconditioner is due on the basis vector of this step of a cycle.
    Step(usize),
    /// The backward error of x is at most the tolerance.
    Converged,
    /// Out of budget, or the numbers are no longer finite.
    Stopped,
}

/// The right-hand side at a size of about 1 (see [`power_of_two_scale`]), which the starting
/// points follow and the solutions leave again.
struct ScaledDemand<'a> {
    b: Cow<'a, [f64]>,
    scale: f64,
}

impl<'a> ScaledDemand<'a> {
    fn new(b: &'a [f64]) -> Self {
        let scale = power_of_two_scale(b);
        let b = match scale {
            1.0 => Cow::Borrowed(b),
            _ => b.iter().map(|v| v / scale).collect(),
        };
        ScaledDemand { b, scale }
    }

    fn scale(&self, x: &mut [f64]) {
        if self.scale != 1.0 {
            x.iter_mut().for_each(|v| *v /= self.scale);
        }
    }

    /// False when the solution is beyond the range of f64.
    fn scale_back(&self, x: &mut [f64]) -> bool {
        if self.scale != 1.0 {
            x.iter_mut().for_each(|v| *v *= self.scale);
        }
        self.scale <= 1.0 || all_finite(x)
    }
}

/// One solve of A x = b, from the starting point in `x`, that stops at every application
/// of the preconditioner and leaves it to the caller: while [`running`](Self::running),
/// the caller overwrites [`vector`](Self::vector) with M⁻¹ of it and calls
/// [`advance`](Self::advance).
///
/// First plain refinement steps, x += M⁻¹ r, while each divides the error by
/// `REFINE_RATE` or more: on a near matrix that is the cheapest iteration, with fewer
/// solves with the factors than GMRES needs. Then right-preconditioned restarted GMRES.
/// The first direction of a GMRES cycle is M⁻¹ r too, so the refinement step that turns out
/// too slow is the first step of the first cycle, and no solve is lost.
///
/// (r, v, z, w and beta keep the names of Saad, Iterative Methods for Sparse Linear
/// Systems, 2nd ed., 2003, chapters 6 and 9)
struct PerturbedSolve<'a> {
    a: &'a Csc,
    b: &'a [f64],
    x: &'a mut [f64],
    tolerance: f64,
    max_preconditioner_solves: usize,
    /// Applications of the preconditioner so far.
    used: usize,
    phase: Phase,
    /// Whether the next step is tried as a refinement step first.
    refining: bool,
    /// b − A x, its norm beta, and the componentwise backward error of x.
    r: Vec<f64>,
    beta: f64,
    backward_error: f64,
    /// The x of a refinement step, and its residual.
    trial_x: Vec<f64>,
    trial_r: Vec<f64>,
    /// The basis of a cycle, z_j = M⁻¹ v_j, and the product of a step. The vectors of a
    /// cycle are kept for the next one.
    v: Vec<Vec<f64>>,
    z: Vec<Vec<f64>>,
    w: Vec<f64>,
    least_squares: LeastSquares,
}

impl<'a> PerturbedSolve<'a> {
    /// `b` and `x` hold `a.n` values. A NaN `tolerance` accepts nothing: the solve is
    /// stopped from the start, and `x` stays as it is.
    fn new(
        a: &'a Csc,
        b: &'a [f64],
        x: &'a mut [f64],
        tolerance: f64,
        max_preconditioner_solves: usize,
    ) -> Self {
        let zeros = || vec![0f64; a.n];
        let mut solve = PerturbedSolve {
            a,
            b,
            x,
            // componentwise test: the normwise one accepts wrong solutions on LCA matrices
            tolerance: tolerance.max(crate::matrix::BACKWARD_ERROR_TARGET),
            max_preconditioner_solves,
            used: 0,
            phase: Phase::Stopped,
            refining: true,
            r: zeros(),
            beta: 0.0,
            backward_error: f64::INFINITY,
            trial_x: zeros(),
            trial_r: zeros(),
            v: Vec::new(),
            z: Vec::new(),
            w: zeros(),
            least_squares: LeastSquares::new(RESTART),
        };
        if tolerance.is_nan() {
            return solve;
        }
        if b.iter().all(|&v| v == 0.0) {
            solve.x.fill(0.0);
            solve.phase = Phase::Converged;
            return solve;
        }
        solve.backward_error =
            a.view().componentwise_backward_error(solve.x, b, &mut solve.r, false);
        solve.start_cycle();
        solve
    }

    fn running(&self) -> bool {
        matches!(self.phase, Phase::Step(_))
    }

    /// The vector the preconditioner is due on (none when the solve is over).
    fn vector(&mut self) -> &mut [f64] {
        match self.phase {
            Phase::Step(k) => &mut self.z[k],
            Phase::Converged | Phase::Stopped => &mut [],
        }
    }

    /// Goes on with the preconditioned [`vector`](Self::vector), up to the next one or to
    /// the end of the solve.
    fn advance(&mut self) {
        let Phase::Step(k) = self.phase else { return };
        self.used += 1;
        if self.refining {
            self.refining = self.refinement_step();
            if self.refining {
                return self.start_cycle();
            }
        }
        self.gmres_step(k);
    }

    /// Ends the solve, or starts a cycle from `x`, whose residual and error are known.
    fn start_cycle(&mut self) {
        self.beta = dot(&self.r, &self.r).sqrt();
        if self.backward_error <= self.tolerance {
            self.phase = Phase::Converged;
        } else if !self.backward_error.is_finite()
            || !is_direction(self.beta)
            || self.used >= self.max_preconditioner_solves
        {
            self.phase = Phase::Stopped;
        } else {
            self.least_squares.start(self.beta);
            self.start_step(0, self.beta);
        }
    }

    /// Takes the vector of step `k` into the basis, `r` (step 0) or `w` divided by its
    /// `norm`, and hands it to the preconditioner.
    fn start_step(&mut self, k: usize, norm: f64) {
        if self.v.len() == k {
            self.v.push(vec![0f64; self.a.n]);
            self.z.push(vec![0f64; self.a.n]);
        }
        let from = if k == 0 { &self.r } else { &self.w };
        self.v[k].iter_mut().zip(from).for_each(|(vq, q)| *vq = q / norm);
        self.z[k].copy_from_slice(&self.v[k]);
        self.phase = Phase::Step(k);
    }

    /// Tries x + M⁻¹ r. Takes it, and returns true, when it is a solution or divides the
    /// error by `REFINE_RATE` or more; else leaves everything as it is.
    fn refinement_step(&mut self) -> bool {
        self.trial_x
            .iter_mut()
            .zip(self.x.iter().zip(&self.z[0]))
            .for_each(|(tq, (xq, zq))| *tq = xq + self.beta * zq);
        let error = self.a.view().componentwise_backward_error(
            &self.trial_x,
            self.b,
            &mut self.trial_r,
            false,
        );
        let taken = error <= self.tolerance || error <= self.backward_error / REFINE_RATE;
        if taken {
            self.x.copy_from_slice(&self.trial_x);
            std::mem::swap(&mut self.r, &mut self.trial_r);
            self.backward_error = error;
        }
        taken
    }

    fn gmres_step(&mut self, k: usize) {
        self.a.matvec(&self.z[k], &mut self.w);
        let hn = orthogonalize(&mut self.w, &self.v[..=k], &mut self.least_squares);
        let cycle_ends = self.least_squares.residual_estimate(k + 1) <= 1e-11 * self.beta
            || !is_direction(hn)
            || k + 1 == RESTART
            || self.used >= self.max_preconditioner_solves;
        if cycle_ends {
            update_iterate(self.x, &self.z[..=k], &self.least_squares);
            self.backward_error =
                self.a.view().componentwise_backward_error(self.x, self.b, &mut self.r, false);
            self.start_cycle();
        } else {
            self.start_step(k + 1, hn);
        }
    }
}

/// Solves A x = b for `a`, a perturbed matrix, from the starting point in `x`, with the
/// factorization of the matrix before the perturbation as the preconditioner:
/// `precondition` overwrites a vector v with M⁻¹ v. What
/// [`Factorization::solve_perturbed`](crate::Factorization::solve_perturbed) does with its
/// own factors; this form takes any preconditioner (feature `internals`). Returns the
/// number of calls of `precondition`, at most `max_preconditioner_solves`, or None if the
/// componentwise backward error ([`Csc::componentwise_backward_error`], every row against
/// its own terms) did not reach `tolerance` (at least 1e-13); a NaN `tolerance` returns
/// None at once.
///
/// Errors found before anything is computed leave `x` untouched:
/// [`Error::DimensionMismatch`] when `b` or `x` does not hold `a.n()` values,
/// [`Error::NonFiniteRhs`] (column 0) for a NaN or infinity in `b`,
/// [`Error::NonFiniteMatrix`] for one in `a`. An error of `precondition` ends the
/// iteration and is returned; `x` is then unspecified.
///
/// The check of a factorization compares its solves with the matrix it was made from,
/// and that is not `a`: a checked solve here would repair towards the wrong matrix. So
/// `precondition` is the factors alone, and the test is done here, on `a`.
pub fn solve_perturbed_with(
    a: &Csc,
    mut precondition: impl FnMut(&mut [f64]) -> Result<(), Error>,
    b: &[f64],
    x: &mut [f64],
    tolerance: f64,
    max_preconditioner_solves: usize,
) -> Result<Option<usize>, Error> {
    same_length(a.n, b)?;
    same_length(a.n, x)?;
    finite_input(std::slice::from_ref(a), b)?;
    let demand = ScaledDemand::new(b);
    demand.scale(x);
    let mut solve = PerturbedSolve::new(a, &demand.b, x, tolerance, max_preconditioner_solves);
    while solve.running() {
        precondition(solve.vector())?;
        solve.advance();
    }
    let (converged, used) = (solve.phase == Phase::Converged, solve.used);
    let representable = demand.scale_back(x);
    Ok((converged && representable).then_some(used))
}

/// The batch form of [`solve_perturbed_with`]: the same iteration for many perturbed
/// matrices (Monte Carlo draws), each with at most `max_preconditioner_solves`, in
/// lockstep, so that every call of `precondition` is one solve of many right-hand sides
/// (BLAS-3). `precondition` gets the vectors of the draws still running, n values each,
/// one after the other. What
/// [`Factorization::solve_perturbed_batch`](crate::Factorization::solve_perturbed_batch)
/// does with its own factors (feature `internals`). Returns the calls of `precondition`,
/// as many as the draw that took the most, and which draws converged (none, with no call,
/// for a NaN `tolerance`). A draw whose numbers overflow ends alone, not converged. An
/// empty batch returns no call and no draw.
///
/// Errors found before anything is computed leave `xs` untouched:
/// [`Error::DimensionMismatch`] unless there is one starting point per matrix, every
/// matrix has the rows of the first, and `b` and every starting point hold that many
/// values (its `expected` is the number of matrices when the count of starting points
/// differs, else the rows);
/// [`Error::NonFiniteRhs`] (column 0) for a NaN or infinity in `b`;
/// [`Error::NonFiniteMatrix`] for one in any matrix. An error of `precondition` ends the
/// iteration and is returned; `xs` is then unspecified.
pub fn solve_perturbed_batch_with(
    matrices: &[Csc],
    mut precondition: impl FnMut(&mut [f64]) -> Result<(), Error>,
    b: &[f64],
    xs: &mut [Vec<f64>],
    tolerance: f64,
    max_preconditioner_solves: usize,
) -> Result<(usize, Vec<bool>), Error> {
    let n_draws = matrices.len();
    if xs.len() != n_draws {
        return Err(Error::DimensionMismatch { expected: n_draws, got: xs.len() });
    }
    let Some(first) = matrices.first() else {
        return Ok((0, Vec::new()));
    };
    let n = first.n;
    same_length(n, b)?;
    for (m, x) in matrices.iter().zip(xs.iter()) {
        if m.n != n {
            return Err(Error::DimensionMismatch { expected: n, got: m.n });
        }
        same_length(n, x)?;
    }
    finite_input(matrices, b)?;
    let demand = ScaledDemand::new(b);
    xs.iter_mut().for_each(|x| demand.scale(x));
    let mut solves: Vec<PerturbedSolve> = matrices
        .iter()
        .zip(xs.iter_mut())
        .map(|(a, x)| PerturbedSolve::new(a, &demand.b, x, tolerance, max_preconditioner_solves))
        .collect();
    let mut applications = 0;
    let mut block = Vec::new();
    while solves.iter().any(|s| s.running()) {
        block.clear();
        for solve in &mut solves {
            block.extend_from_slice(solve.vector());
        }
        precondition(&mut block)?;
        applications += 1;
        for (solve, column) in solves.iter_mut().filter(|s| s.running()).zip(block.chunks_exact(n))
        {
            solve.vector().copy_from_slice(column);
            solve.advance();
        }
    }
    let converged: Vec<bool> = solves.iter().map(|s| s.phase == Phase::Converged).collect();
    let solved =
        xs.iter_mut().zip(converged).map(|(x, converged)| demand.scale_back(x) && converged);
    Ok((applications, solved.collect()))
}
