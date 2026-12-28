//! Reuse of the symbolic analysis across factorizations of matrices with the same
//! sparsity pattern: an LCA database keeps its pattern while values change (a new
//! calculation, a parameter set, a Monte Carlo draw from another process), so the
//! ordering, block structure and supernodes are computed once per pattern.
//!
//! A [`Cache`] is a value the caller owns. The crate has no instance of its own: a
//! program that wants one for the whole process puts it in a `static`
//! (`static CACHE: Cache = Cache::new();`).
//!
//! What a cache keeps and whether its one-shot solve tries GMRES are a [`CacheConfig`],
//! given to [`Cache::with_config`]. Nothing here is read from the environment.
use crate::error::Error;
use crate::factorization::{Factorization, Symbolic};
use crate::iterative::Preconditioner;
use crate::matrix::{Csc, all_finite};
use crate::options::Options;
use crate::threads::Threads;
use std::sync::{Arc, Mutex};

/// Whether [`Cache::solve_once`] tries GMRES before it factorizes, and with which
/// preconditioner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Gmres {
    /// Never: every matrix that is not the kept one is factorized. The setting for a
    /// program whose matrices GMRES cannot solve (input-output tables far from diagonal
    /// dominance, say): there a one-shot solve declines when its error has not halved
    /// against the measure at least 32 products earlier, at most after its budget of
    /// products, and the factorization answers. Each new matrix of that pattern pays
    /// that attempt before its factorization.
    Off,
    /// The first time a matrix is seen, with the preconditioner that suits each loop of
    /// its supply chain ([`Preconditioner::Auto`], read on the loop's own entries):
    /// Gauss–Seidel in supply-chain order for the loops of process databases, the
    /// diagonal for dense input-output tables.
    #[default]
    Auto,
    /// As `Auto`, with the diagonal preconditioner for every loop, small cycles included.
    /// On a process database, or on a small cycle of tightly coupled processes, that may
    /// not converge: the solve then falls back as whenever GMRES declines (see
    /// [`Cache::solve_once`]). It changes nothing for a matrix without loops, which is
    /// answered by substitution either way.
    Jacobi,
}

/// What a [`Cache`] keeps and how its [`solve_once`](Cache::solve_once) answers. The
/// default is what [`Cache::new`] uses.
///
/// ```
/// use fastlca_solver::{Cache, CacheConfig, Gmres};
/// // every one-shot solve factorizes; the factors and four analyses are kept
/// static CACHE: Cache = Cache::with_config(CacheConfig::new().gmres(Gmres::Off));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct CacheConfig {
    /// GMRES in `solve_once`. Default: [`Gmres::Auto`].
    pub gmres: Gmres,
    /// How many analyses are kept, one per sparsity pattern and set of options that
    /// shape it. Default 4. With 0 every call of [`Cache::analyze`] analyzes. Each kept
    /// analysis keeps the work buffers of its factorizations (up to two per float type,
    /// each at most 256 MB), so that the next factorization of its pattern does not fault
    /// them in again.
    pub max_analyses: usize,
    /// Whether `solve_once` keeps the last factorization, to answer later calls for the
    /// same matrix from it. Default true. The factors are the largest thing a cache
    /// holds, so it keeps those of one matrix.
    pub keep_factors: bool,
    /// Threads of the analyses the cache makes ([`Cache::analyze`], and through it
    /// [`Cache::solve_once`]), in place of the thread count of the options, which
    /// everything else keeps: the factorizations, solves and GMRES of a `Symbolic` the
    /// cache hands back. The analysis gives the same result with any count, so the
    /// answers do not change. None (the default): the thread count of the options.
    /// A count as in [`Options::threads`]: 0 is every core.
    ///
    /// Only a matrix of more than 2²⁰ entries splits its analysis. After one, the cache
    /// keeps an idle pool of that many threads until [`Cache::clear`] or its drop.
    pub analysis_threads: Option<usize>,
}

impl CacheConfig {
    /// The default configuration.
    pub const fn new() -> CacheConfig {
        CacheConfig {
            gmres: Gmres::Auto,
            max_analyses: 4,
            keep_factors: true,
            analysis_threads: None,
        }
    }

    /// Sets [`gmres`](CacheConfig::gmres).
    pub const fn gmres(mut self, gmres: Gmres) -> CacheConfig {
        self.gmres = gmres;
        self
    }

    /// Sets [`max_analyses`](CacheConfig::max_analyses).
    pub const fn max_analyses(mut self, max_analyses: usize) -> CacheConfig {
        self.max_analyses = max_analyses;
        self
    }

    /// Sets [`keep_factors`](CacheConfig::keep_factors).
    pub const fn keep_factors(mut self, keep: bool) -> CacheConfig {
        self.keep_factors = keep;
        self
    }

    /// Sets [`analysis_threads`](CacheConfig::analysis_threads) to `threads`.
    pub const fn analysis_threads(mut self, threads: usize) -> CacheConfig {
        self.analysis_threads = Some(threads);
        self
    }
}

impl Default for CacheConfig {
    fn default() -> Self {
        CacheConfig::new()
    }
}

/// How a [`Cache::solve_once`] call was answered.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolvedBy {
    /// Preconditioned GMRES, no factorization: GMRES ran on at least one loop of the
    /// supply chain (see [`GmresPlan::new`](crate::iterative::GmresPlan::new)), and the
    /// rest of x was substituted around the loops.
    Gmres,
    /// Substitution in supply-chain order, no factorization and no iteration: the matrix
    /// has no loop, or the demand reaches none, so x is exact up to rounding.
    Substitution,
    /// Factorized now (GMRES declined or this matrix was seen before).
    NewFactorization,
    /// The kept factorization of an identical matrix.
    KeptFactors,
    /// The right-hand side is zero, so is the solution: nothing was solved, and nothing
    /// is kept for the next call.
    ZeroRhs,
}

/// The plan of GMRES for one pattern (the plan keeps the pattern), with the settings it
/// was made for (the preconditioner as given, `Auto` included).
struct PlanEntry {
    threads: usize,
    transpose: bool,
    preconditioner: Preconditioner,
    plan: crate::iterative::GmresPlan,
}

/// The analyses of the last patterns, the last factorization, and what `solve_once`
/// needs to answer a single solve the cheapest way. Shared between threads by reference:
/// every method takes `&self`.
///
/// What it keeps is bounded by its [`CacheConfig`]: the analyses (each with the work
/// buffers of its factorizations, see [`CacheConfig::max_analyses`]), one factorization
/// and one GMRES plan. A program that alternates between several matrices keeps a cache,
/// or a [`Factorization`], for each.
///
/// The analyses a cache gives out with more than one thread ([`Options::threads`]) share
/// one pool per thread count, whatever their pattern: a program that keeps one cache
/// has one set of threads for each count it asks for. The cache keeps the pool of every
/// count it was asked for until [`clear`](Cache::clear) or its drop (a pool is made the
/// first time work is split on it); a pool ends when the cache has let it go and every
/// analysis and factorization made on it is gone.
pub struct Cache {
    config: CacheConfig,
    /// The threads of the analyses, one per thread count above 1 asked for.
    threads: Mutex<Vec<Threads>>,
    /// The last `config.max_analyses` analyses. A lookup takes the lock only to copy the
    /// pointers, and compares patterns after releasing it. A miss does compare under the
    /// lock: once it has its new analysis, it drops a kept one of the same pattern (as
    /// many comparisons as analyses are kept).
    analyses: Mutex<Vec<Symbolic>>,
    /// The last factorized matrix (one, to bound memory). Behind `Arc`: a solve takes the
    /// lock only to copy the pointer, so threads solve with the kept factors at the same
    /// time.
    factorization: Mutex<Option<Arc<Factorization>>>,
    plan: Mutex<Option<PlanEntry>>,
    /// The matrices recently solved without factorization, by fingerprint: a matrix found
    /// here came before, and is factorized instead of solved by GMRES again. A
    /// fingerprint only chooses that way: the kept factors answer a matrix after a
    /// comparison of its pattern and values (`factors_are_of`), never by its fingerprint.
    seen: Mutex<Vec<u64>>,
}

impl Default for Cache {
    fn default() -> Self {
        Cache::new()
    }
}

/// Lanes of `fingerprint`.
const LANES: usize = 8;

/// The fingerprint of a matrix: FNV-1a steps over its size, its pattern and the bit
/// patterns of its values, in `LANES` independent lanes (word i of each array goes to
/// lane i mod `LANES`), folded into one by `LANES` more steps. A step, h = (h ^ w) · p
/// with p odd, is a bijection of h for each word w and of w for each h, and so is each
/// step of the fold for its lane: a change of any one word changes the fingerprint. The
/// lanes do not wait for each other, so the processor works on them at the same time:
/// one chain would be slower.
fn fingerprint(a: &Csc) -> u64 {
    const BASIS: u64 = 0xcbf29ce484222325;
    const PRIME: u64 = 0x100000001b3;
    fn hash_words<T: Copy>(h: &mut [u64; LANES], words: &[T], bits: impl Fn(T) -> u64) {
        let mut chunks = words.chunks_exact(LANES);
        for chunk in &mut chunks {
            for (h, &w) in h.iter_mut().zip(chunk) {
                *h = (*h ^ bits(w)).wrapping_mul(PRIME);
            }
        }
        for (h, &w) in h.iter_mut().zip(chunks.remainder()) {
            *h = (*h ^ bits(w)).wrapping_mul(PRIME);
        }
    }
    let mut h = [BASIS; LANES];
    hash_words(&mut h, &[a.n], |v| v as u64);
    hash_words(&mut h, &a.colptr, |v| v as u64);
    hash_words(&mut h, &a.rowidx, |v| v as u64);
    hash_words(&mut h, &a.values, f64::to_bits);
    h.iter().fold(BASIS, |f, &lane| (f ^ lane).wrapping_mul(PRIME))
}

impl Cache {
    /// An empty cache with the default configuration.
    pub const fn new() -> Cache {
        Cache::with_config(CacheConfig::new())
    }

    /// An empty cache that keeps and solves as `config` says.
    pub const fn with_config(config: CacheConfig) -> Cache {
        Cache {
            config,
            threads: Mutex::new(Vec::new()),
            analyses: Mutex::new(Vec::new()),
            factorization: Mutex::new(None),
            plan: Mutex::new(None),
            seen: Mutex::new(Vec::new()),
        }
    }

    /// The configuration this cache was made with.
    pub fn config(&self) -> CacheConfig {
        self.config
    }

    /// The threads of this cache for `count` of them: its pool of that count, made now if
    /// it has none.
    fn threads(&self, count: usize) -> Threads {
        let want = Threads::new(count);
        if want.count() == 1 {
            return want;
        }
        let mut kept = self.threads.lock().unwrap();
        match kept.iter().find(|t| t.count() == want.count()) {
            Some(t) => t.clone(),
            None => {
                kept.push(want.clone());
                want
            }
        }
    }

    /// The analysis of `a` with `options`: the kept one (a pointer copy) when a matrix
    /// with the same pattern was analyzed before with options that shape the analysis the
    /// same way ([`Symbolic::with_options`]), else a new one, which is kept. Returns it
    /// with whether it was a hit. A cache that keeps no analyses
    /// ([`CacheConfig::max_analyses`] 0) makes a new one every time.
    ///
    /// On a hit the alignment of the rows, if the matrix needs one, is the one of the
    /// matrix that was analyzed first (see [`Symbolic`]).
    pub fn analyze(&self, a: &Csc, options: &Options) -> Result<(Symbolic, bool), Error> {
        // (the thread count resolved once for the whole call: 0 is the core count)
        let opts = &options.threads(Options::resolve_thread_count(options.threads));
        let off = self.config.max_analyses == 0;
        if !off {
            let entries = self.analyses.lock().unwrap().clone();
            if let Some(hit) = entries
                .iter()
                .filter(|s| s.same_pattern(a))
                .find_map(|s| s.with_options_on(*opts, self.threads(opts.threads)))
            {
                return Ok((hit, true));
            }
        }
        let analysis = self.threads(self.config.analysis_threads.unwrap_or(opts.threads));
        let sym = Symbolic::new_on(a, opts, &analysis, self.threads(opts.threads))?;
        if !off {
            let mut kept = self.analyses.lock().unwrap();
            // (another thread may have analyzed the same pattern meanwhile)
            kept.retain(|s| !(s.same_pattern(a) && s.with_options(*opts).is_some()));
            if kept.len() >= self.config.max_analyses {
                kept.remove(0);
            }
            kept.push(sym.clone());
        }
        Ok((sym, false))
    }

    /// The kept factorization, if any (the lock is held for the copy of the pointer only).
    fn kept_factorization(&self) -> Option<Arc<Factorization>> {
        self.factorization.lock().unwrap().clone()
    }

    /// Drops the kept analyses, factorization and iteration plan, and the cache's hold on
    /// its threads (which end once nothing made on them is left).
    pub fn clear(&self) {
        self.threads.lock().unwrap().clear();
        self.analyses.lock().unwrap().clear();
        let _kept = self.factorization.lock().unwrap().take();
        *self.plan.lock().unwrap() = None;
        self.seen.lock().unwrap().clear();
    }

    /// One linear system A x = b (or Aᵀ x = b) for which no factorization is known to be
    /// needed again, answered the cheapest way (ski rental): the first time a matrix is
    /// seen, GMRES ([`Gmres::Auto`] by default), which needs no factorization and on most
    /// LCA matrices reaches f64 accuracy in a few dozen products per loop; it hands over
    /// to the factorization when its error stops halving (see
    /// [`GmresPlan::solve`](crate::iterative::GmresPlan::solve)). The second time the same
    /// matrix comes, more solves are likely, so it is factorized (through the kept
    /// analyses) and the factors are kept for later calls. `b` is overwritten with x.
    /// `options` are the options of the factorized path.
    ///
    /// An answer of GMRES has a componentwise backward error of at most 1e-13 on each loop,
    /// as [`Csc::componentwise_backward_error`] measures it on the loop's rows and columns,
    /// whatever the tolerance of `options`; on the whole matrix, at most that plus the
    /// rounding of the residual (see "Accuracy" in the crate's documentation).
    ///
    /// GMRES runs on each loop of the supply chain (each cycle of two processes or more),
    /// and the rest of x is substituted around them
    /// ([`GmresPlan::new`](crate::iterative::GmresPlan::new)). A matrix without loops, or a
    /// demand that reaches none, is answered by that substitution alone, exact up to
    /// rounding: [`SolvedBy::Substitution`] instead of [`SolvedBy::Gmres`].
    ///
    /// A singular matrix has no answer that means anything, and none of the paths can
    /// always tell. Exactly singular, it is most often [`Error::Singular`] from the
    /// factorization. Singular to rounding, GMRES on its loop may decline and the
    /// factorization answer, or GMRES itself answer: either way `Ok`, with an x as large
    /// as the inverse of the distance to singularity (1e15 for a cycle whose columns of Z
    /// sum to 1 − 1e-15) that passes the componentwise test.
    ///
    /// The [`CacheConfig`] of the cache changes this: without GMRES ([`Gmres::Off`])
    /// every matrix that is not the kept one is factorized, and without kept factors
    /// every call after the first for a matrix factorizes it again.
    ///
    /// A `b` of zeros is answered without a solve, with [`SolvedBy::ZeroRhs`]: x = 0, and
    /// the cache keeps nothing of the call (the scans of [`Options::check_finite`] still
    /// run first).
    ///
    /// `b` must hold `a.n()` values: otherwise the error is [`Error::DimensionMismatch`]
    /// and `b` is untouched. After any other error `b` is all NaN.
    ///
    /// ```
    /// use fastlca_solver::{Cache, Csc, Options, SolvedBy};
    ///
    /// # fn main() -> Result<(), fastlca_solver::Error> {
    /// // A = [ 1.0 -0.5  0.0 ]
    /// //     [-0.2  1.0 -0.1 ]
    /// //     [ 0.0 -0.3  1.0 ]
    /// let a = Csc::from_triplets(3, vec![(0, 0, 1.0), (1, 0, -0.2), (0, 1, -0.5), (1, 1, 1.0), (2, 1, -0.3), (1, 2, -0.1), (2, 2, 1.0)]);
    /// let cache = Cache::new();
    /// let opts = Options::default();
    ///
    /// // the first time this matrix comes: GMRES, no factorization
    /// let mut x = vec![1.0, 0.0, 0.0];
    /// assert_eq!(cache.solve_once(&a, &mut x, &opts, false)?, SolvedBy::Gmres);
    /// // the second time: factorized, and the factors are kept for the next calls
    /// let mut y = vec![1.0, 0.0, 0.0];
    /// assert_eq!(cache.solve_once(&a, &mut y, &opts, false)?, SolvedBy::NewFactorization);
    ///
    /// let want = [97.0 / 87.0, 20.0 / 87.0, 6.0 / 87.0];
    /// for v in [&x, &y] {
    ///     assert!(v.iter().zip(want).all(|(x, w)| (x - w).abs() < 1e-12));
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn solve_once(
        &self,
        a: &Csc,
        b: &mut [f64],
        options: &Options,
        transpose: bool,
    ) -> Result<SolvedBy, Error> {
        if b.len() != a.n {
            return Err(Error::DimensionMismatch { expected: a.n, got: b.len() });
        }
        let out = self.solve_once_sized(a, b, options, transpose);
        if out.is_err() {
            b.iter_mut().for_each(|v| *v = f64::NAN);
        }
        out
    }

    /// `solve_once` for a right-hand side of the size of the matrix.
    fn solve_once_sized(
        &self,
        a: &Csc,
        b: &mut [f64],
        opts: &Options,
        transpose: bool,
    ) -> Result<SolvedBy, Error> {
        // (the count the options stand for, resolved once for the whole call: the plans
        // kept for 5000 threads and for 1024 are the same, and so are those for 0 and for
        // the core count)
        let opts = &opts.threads(Options::resolve_thread_count(opts.threads));
        let threads = opts.threads;
        // (`a` is valid, as every `Csc` is: `Csc::new` refused a malformed one. A kept
        // plan is used for a matrix with the pattern it was made for, the kept factors for
        // one with the analyzed pattern (`same_pattern` of each). The checks of a GMRES
        // solve are these and that one: its solve does not repeat them. Without the scans
        // (`Options::check_finite` off) a NaN or an infinity goes on to the solves, which
        // do not panic on it)
        if opts.check_finite {
            if !all_finite(b) {
                return Err(Error::NonFiniteRhs { column: 0 });
            }
            if !all_finite(&a.values) {
                return Err(Error::NonFiniteMatrix);
            }
        }
        if b.iter().all(|&v| v == 0.0) {
            return Ok(SolvedBy::ZeroRhs); // x = 0
        }
        let solve = |lu: &Factorization, b: &mut [f64]| {
            if transpose { lu.solve_transposed(b) } else { lu.solve(b) }
        };
        if let Some(lu) = self.kept_factorization()
            && lu.symbolic().options().same_as(opts)
            && lu.factors_are_of(a)
        {
            solve(&lu, b)?;
            return Ok(SolvedBy::KeptFactors);
        }
        let matrix_fingerprint = fingerprint(a);
        let gmres = self.config.gmres != Gmres::Off;
        let seen = {
            let mut s = self.seen.lock().unwrap();
            let hit = s.contains(&matrix_fingerprint);
            if !hit {
                if s.len() >= 16 {
                    s.remove(0);
                }
                s.push(matrix_fingerprint);
            }
            hit
        };
        if gmres && !seen {
            let n = a.n;
            // basis memory capped at ~16 MB
            let restart = (2_000_000 / n.max(1)).clamp(20, 120);
            // Gauss–Seidel in supply-chain (block triangular) order: exact on the acyclic
            // part, so GMRES only iterates on the loops; the diagonal for dense tables,
            // or when the configuration says so
            let preconditioner = if self.config.gmres == Gmres::Jacobi {
                Preconditioner::Jacobi
            } else {
                Preconditioner::Auto
            };
            // the plan (layout, order, preconditioner structure) is reused for the same
            // pattern
            let mut slot = self.plan.lock().unwrap().take();
            let fits = |p: &PlanEntry| {
                p.threads == threads
                    && p.transpose == transpose
                    && p.preconditioner == preconditioner
                    && p.plan.same_pattern(a)
            };
            if !slot.as_ref().is_some_and(fits) {
                // (a matrix GMRES cannot take, such as one without a diagonal entry, is
                // factorized: every error of the plan means that)
                slot = crate::iterative::GmresPlan::new(a, transpose, preconditioner)
                    .ok()
                    .map(|mut plan| {
                        plan.set_pool(self.threads(threads));
                        plan
                    })
                    .map(|plan| PlanEntry { threads, transpose, preconditioner, plan });
            }
            if let Some(mut e) = slot {
                // always from zero: an initial guess taken from an earlier call would make
                // the result depend on the history of the process. (The tolerance 1e-15
                // sets only the target of a cycle, 0.5 · 1e-15 · ‖b‖∞: an answer is accepted
                // at 1e-13. A looser target makes some single demands decline that this one
                // answers.)
                let mut x = vec![0f64; n];
                let stats = e.plan.solve_prechecked(&a.values, b, &mut x, 1e-15, restart, 150);
                let done = stats.converged;
                if done {
                    b.copy_from_slice(&x);
                }
                *self.plan.lock().unwrap() = Some(e);
                if done {
                    return Ok(if stats.loops == 0 {
                        SolvedBy::Substitution
                    } else {
                        SolvedBy::Gmres
                    });
                }
            }
        }
        // (the analysis was just found by the pattern of `a` or made from it: the values
        // alone, without a second comparison of the pattern)
        let (sym, _) = self.analyze(a, opts)?;
        let lu = sym.factor_values(&a.values)?;
        // (the result is returned after the factors are stored: they are kept even when
        // the solve returns an error)
        let solved = solve(&lu, b);
        if self.config.keep_factors {
            // (the factorization it replaces is freed after the lock is released)
            let _replaced = self.factorization.lock().unwrap().replace(Arc::new(lu));
        }
        solved.map(|()| SolvedBy::NewFactorization)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A change of any one value changes the fingerprint: every position of a small
    /// matrix (more entries than lanes, and not a multiple of them), several bits each.
    /// Two calls on the same values agree.
    #[test]
    fn a_change_of_any_one_value_changes_the_fingerprint() {
        let a = Csc::from_triplets(
            7,
            (0..7)
                .flat_map(|j| {
                    [
                        (j, j, 1.0 + j as f64),
                        ((j + 2) % 7, j, -0.25 / (1.0 + j as f64)),
                        ((j + 5) % 7, j, 0.0),
                    ]
                })
                .collect(),
        );
        assert!(a.nnz() > LANES && !a.nnz().is_multiple_of(LANES));
        let matrix_fingerprint = fingerprint(&a);
        assert_eq!(matrix_fingerprint, fingerprint(&a.clone()));
        for p in 0..a.nnz() {
            for bit in [0, 1, 17, 31, 32, 51, 52, 62, 63] {
                let mut b = a.clone();
                b.values[p] = f64::from_bits(a.values[p].to_bits() ^ (1 << bit));
                assert_ne!(fingerprint(&b), matrix_fingerprint, "value {p}, bit {bit}");
            }
        }
    }
}
