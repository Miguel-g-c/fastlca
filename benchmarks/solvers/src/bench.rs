//! Timing protocol for one (matrix, solver) pair.
//!
//! Workloads, each mapped to what openLCA / Brightway do with the technology matrix:
//! * analyze + factor            : any calculation (openLCA FactorizationSolver, bw2calc lci)
//! * refactor (same pattern)     : Monte Carlo iterations (openLCA Simulator, bw2calc MC)
//! * solve  A x = d              : scaling vector of a demand
//! * solve  Aᵀ y = c             : one indicator's intensities for *all* processes at once
//! * intensities (q × Aᵀ solves) : rows of C·B·A⁻¹ for q indicators = everything an
//!   upstream tree / Sankey / contribution tree reads, instead of one solve per expanded node
//! * inverse (from the factors)  : openLCA "eager" results / InversionResult (A⁻¹ explicit)

use crate::solvers::{self, LuSolver};
use fastlca_solver::Csc;
use rand::rngs::StdRng;
use rand::{RngExt as _, SeedableRng};
use rayon::prelude::*;
use std::sync::Barrier;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[derive(Default)]
pub struct RunCfg {
    pub solver: String,
    pub reps: usize,
    pub threads: usize,
    pub inv_cols: usize, // 0 = all columns
    pub inv_threads: usize,
    pub q: usize,
    pub skip_inverse: bool,
    pub block: usize,
    /// Monte Carlo iterations (0 = skip): new values each iteration, refactor + solve
    pub monte_carlo_draws: usize,
    pub monte_carlo_sigma: f64,
    pub monte_carlo_threads: usize,
}

/// Monte Carlo: every non-zero is multiplied by exp(σ z), z ~ N(0,1), per iteration
/// (log-normal uncertainty as in ecoinvent pedigree data). Each iteration does the
/// numeric refactorization (same pattern) and one solve for the scaling vector.
pub fn monte_carlo(a: &Csc, cfg: &RunCfg, out: &mut Out) {
    use rand_distr::{Distribution, Normal};
    let n = a.n();
    let iters = cfg.monte_carlo_draws;
    let draw = |seed: u64| -> Csc {
        let mut rng = StdRng::seed_from_u64(seed);
        let z = Normal::new(0.0, cfg.monte_carlo_sigma).unwrap();
        let mut b = a.clone();
        for v in b.values_mut().iter_mut() {
            *v *= z.sample(&mut rng).exp();
        }
        b
    };
    let mut rhs = vec![0f64; n];
    rhs[n / 2] = 1.0; // one functional unit
    let run = |seeds: std::ops::Range<u64>| -> (f64, f64) {
        let mut s = solvers::make(&cfg.solver, cfg.threads, a);
        s.analyze(a);
        s.factor(a);
        let mut worst = 0f64;
        let mut t = 0.0;
        for seed in seeds {
            let b = draw(seed);
            let mut x = rhs.clone();
            t += time(|| {
                s.refactor(&b);
                s.solve(&b, &mut x, 1, false);
            });
            worst = largest([worst, backward_error(&b, &x, &rhs, false)]);
        }
        (t, worst)
    };
    let (t, mut worst) = run(1000..1000 + iters as u64);
    out.num("mc_iter_s", t / iters as f64);
    if cfg.monte_carlo_threads > 1 {
        let pool =
            rayon::ThreadPoolBuilder::new().num_threads(cfg.monte_carlo_threads).build().unwrap();
        let per = iters.div_ceil(cfg.monte_carlo_threads);
        let runs: Vec<(f64, f64)> = pool.install(|| {
            (0..cfg.monte_carlo_threads)
                .into_par_iter()
                .map(|w| {
                    let first = 5000 + (w * per) as u64;
                    run(first..first + per as u64)
                })
                .collect()
        });
        worst = largest(runs.iter().map(|run| run.1).chain([worst]));
        // each thread by its own clock, which runs in the refactorizations and the solves only
        let draws_per_second = runs.iter().map(|run| per as f64 / run.0).sum();
        out.num("mc_throughput_per_s", draws_per_second);
    }
    out.num("mc_worst_resid", worst);
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let m = v.len() / 2;
    if v.len() % 2 == 1 { v[m] } else { 0.5 * (v[m - 1] + v[m]) }
}

/// The median as `<key>_s` and the best as `<key>_min_s`.
fn times(out: &mut Out, key: &str, v: &mut [f64]) {
    out.num(&format!("{key}_s"), median(v));
    // sorted by `median`
    out.num(&format!("{key}_min_s"), v[0]);
}

/// FNV-1a over the bit patterns of a solution (as crates/solver/tests/bits.rs): two runs
/// gave the same answer when their hashes are equal.
fn bits_hash(x: &[f64]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for v in x {
        h ^= v.to_bits();
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

pub fn time<F: FnMut()>(mut f: F) -> f64 {
    let t = Instant::now();
    f();
    t.elapsed().as_secs_f64()
}

/// The largest of some non-negative numbers, and NaN when one of them is NaN (`f64::max`
/// would skip it): a solve that failed leaves NaN, and its error must not read as 0.
pub fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0, |top, v| if v > top || v.is_nan() { v } else { top })
}

/// The sparse backward error of a solution (Arioli, Demmel and Duff 1989), as the refinement of
/// UMFPACK computes it, with Aᵀ for A in a transposed solve. It is the largest
/// |b - A x| / (|A| |x| + |b|) of the rows, and does not depend on their units. A row whose terms are
/// all rounding noise is measured against |A| |x| + |A| max |x| instead: a process that a product
/// does not use has the amount 0, and a computed 1e-30 there is not an error of 100%. The sum of the
/// largest of both kinds. NaN when a value is not a number.
pub fn backward_error(a: &Csc, x: &[f64], b: &[f64], transpose: bool) -> f64 {
    let n = a.n();
    let (mut residual, mut terms, mut row_sums) = (b.to_vec(), vec![0f64; n], vec![0f64; n]);
    for j in 0..n {
        for p in a.colptr()[j]..a.colptr()[j + 1] {
            let i = a.rowidx()[p];
            let (row, column) = if transpose { (j, i) } else { (i, j) };
            let term = a.values()[p] * x[column];
            residual[row] -= term;
            terms[row] += term.abs();
            row_sums[row] += a.values()[p].abs();
        }
    }
    let largest_x = largest(x.iter().map(|v| v.abs()));
    let (mut in_own_terms, mut in_largest_x) = (0.0, 0.0);
    for i in 0..n {
        let (own, bound) = (terms[i] + b[i].abs(), row_sums[i] * largest_x);
        let noise = 1000.0 * n as f64 * f64::EPSILON * (bound + b[i].abs());
        if own.is_nan() || own > noise {
            in_own_terms = largest([in_own_terms, residual[i].abs() / own]);
        } else if noise > 0.0 {
            in_largest_x = largest([in_largest_x, residual[i].abs() / (terms[i] + bound)]);
        }
    }
    in_own_terms + in_largest_x
}

/// Solves for the columns `cols` of A⁻¹ and drops them.
fn inverse_block(s: &dyn LuSolver, a: &Csc, cols: &[usize]) {
    let n = a.n();
    let k = cols.len();
    let mut b = vec![0f64; n * k];
    for (t, &c) in cols.iter().enumerate() {
        b[t * n + c] = 1.0;
    }
    s.solve(a, &mut b, k, false);
    std::hint::black_box(&b);
}

/// The seconds to solve for these blocks of columns, shared out between the threads. Before
/// the clock is what happens once: the copies of the factors that a solver needs for each
/// thread, the start of the threads, and a first block for each, slower because its memory is
/// new. From a part of the columns, all this would be multiplied with the rest.
fn block_solves(s: &dyn LuSolver, a: &Csc, blocks: &[&[usize]], threads: usize) -> f64 {
    if threads <= 1 {
        inverse_block(s, a, blocks[0]);
        return time(|| blocks.iter().for_each(|columns| inverse_block(s, a, columns)));
    }
    let copies: Vec<_> = (0..threads).map(|_| s.per_thread(a)).collect();
    let next = AtomicUsize::new(0);
    let start = Barrier::new(threads + 1);
    let clock = std::thread::scope(|scope| {
        for copy in &copies {
            let own = copy.as_deref().unwrap_or(s);
            let (next, start) = (&next, &start);
            scope.spawn(move || {
                inverse_block(own, a, blocks[0]);
                start.wait();
                while let Some(columns) = blocks.get(next.fetch_add(1, Ordering::Relaxed)) {
                    inverse_block(own, a, columns);
                }
            });
        }
        start.wait();
        Instant::now()
    });
    clock.elapsed().as_secs_f64()
}

pub struct Out {
    pub fields: Vec<(String, String)>,
}

impl Out {
    fn num(&mut self, k: &str, v: f64) {
        let s = if v.is_finite() { format!("{v:.6e}") } else { "null".into() };
        self.fields.push((k.into(), s));
    }
    fn int(&mut self, k: &str, v: usize) {
        self.fields.push((k.into(), v.to_string()));
    }
    fn str(&mut self, k: &str, v: &str) {
        self.fields.push((k.into(), format!("\"{}\"", v.replace('"', "'"))));
    }
    pub fn json(&self) -> String {
        let body: Vec<String> = self.fields.iter().map(|(k, v)| format!("\"{k}\":{v}")).collect();
        format!("{{{}}}", body.join(","))
    }
}

pub fn run(a: &Csc, cfg: &RunCfg, out: &mut Out) {
    let n = a.n();
    let mut s: Box<dyn LuSolver> = solvers::make(&cfg.solver, cfg.threads, a);
    let reps = cfg.reps.max(1);
    let warm = if reps > 1 { 1 } else { 0 };

    let (mut t_an, mut t_fa, mut t_re) = (vec![], vec![], vec![]);
    for r in 0..reps + warm {
        let ta = time(|| s.analyze(a));
        let tf = time(|| s.factor(a));
        let tr = time(|| s.refactor(a));
        if r >= warm {
            t_an.push(ta);
            t_fa.push(tf);
            t_re.push(tr);
        }
    }
    times(out, "analyze", &mut t_an);
    times(out, "factor", &mut t_fa);
    times(out, "refactor", &mut t_re);
    let lnz = s.lu_nnz();
    if lnz > 0 {
        out.int("lu_nnz", lnz)
    } else {
        out.str("lu_nnz", "n/a")
    }

    // single right-hand sides, A and Aᵀ
    let mut rng = StdRng::seed_from_u64(7);
    let b: Vec<f64> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
    let nsolve = if n <= 5000 { 20 } else { 10 }.max(reps);
    for (tag, tr) in [("solve", false), ("tsolve", true)] {
        let mut x = b.clone();
        s.solve(a, &mut x, 1, tr);
        out.num(&format!("{tag}_resid"), backward_error(a, &x, &b, tr));
        out.str(&format!("{tag}_hash"), &bits_hash(&x));
        let mut ts = vec![];
        for _ in 0..nsolve {
            let mut x = b.clone();
            ts.push(time(|| s.solve(a, &mut x, 1, tr)));
        }
        times(out, tag, &mut ts);
    }

    // q indicator intensity rows: (C B) A⁻¹ = (A⁻ᵀ (C B)ᵀ)ᵀ, one block of q Aᵀ-solves
    let q = cfg.q;
    let mut bq: Vec<f64> = (0..n * q).map(|_| rng.random_range(0.0..1.0)).collect();
    let mut tq = vec![];
    for _ in 0..reps {
        let mut x = bq.clone();
        tq.push(time(|| s.solve(a, &mut x, q, true)));
    }
    s.solve(a, &mut bq, q, true);
    times(out, "intensities", &mut tq);
    out.str("intensities_hash", &bits_hash(&bq));
    if !cfg.skip_inverse {
        inverse_times(s.as_ref(), a, cfg, out);
    }
    // a solve or factorization that failed since the last factorization (the solves then
    // gave NaN): fastLCA's check of every solve passed when this is null
    match s.error() {
        Some(why) => out.str("error", &why),
        None => out.fields.push(("error".into(), "null".into())),
    }
}

/// The seconds of the explicit inverse from the factors: by the solver's own way when it has
/// one, always for all n columns, or by solving for the columns. With `inv_cols`, about that
/// many are solved for, in blocks spread evenly over all of them, and the time of n columns is
/// extrapolated. Every thread gets the same number of blocks, at least one.
fn inverse_times(s: &dyn LuSolver, a: &Csc, cfg: &RunCfg, out: &mut Out) {
    let n = a.n();
    if let Some(seconds) = s.native_inverse() {
        out.num("inverse_s", seconds);
        out.int("inverse_cols", n);
        return;
    }
    let order = s.rhs_order().unwrap_or_else(|| (0..n).collect());
    let mut blocks: Vec<&[usize]> = order.chunks(cfg.block).collect();
    let wanted = cfg.inv_cols.div_ceil(cfg.block).next_multiple_of(cfg.inv_threads.max(1));
    if 0 < wanted && wanted < blocks.len() {
        blocks = (0..wanted).map(|k| blocks[k * blocks.len() / wanted]).collect();
    }
    let solved: usize = blocks.iter().map(|columns| columns.len()).sum();
    let seconds = block_solves(s, a, &blocks, cfg.inv_threads);
    out.num("inverse_s", seconds * n as f64 / solved as f64);
    out.int("inverse_cols", solved);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::time::Duration;

    const SETUP: Duration = Duration::from_millis(300);
    const COLUMN: Duration = Duration::from_micros(100);

    /// A solver that only takes its time, and notes the columns it solved for.
    struct Sleeper {
        native: bool,
        solved: Mutex<usize>,
    }

    impl LuSolver for Sleeper {
        fn analyze(&mut self, _a: &Csc) {}
        fn factor(&mut self, _a: &Csc) {}
        fn lu_nnz(&self) -> usize {
            0
        }
        fn solve(&self, _a: &Csc, _b: &mut [f64], k: usize, _transpose: bool) {
            *self.solved.lock().unwrap() += k;
            std::thread::sleep(COLUMN * k as u32);
        }
        fn per_thread(&self, _a: &Csc) -> Option<Box<dyn LuSolver>> {
            std::thread::sleep(SETUP);
            Some(Box::new(Sleeper { native: false, solved: Mutex::new(0) }))
        }
        fn native_inverse(&self) -> Option<f64> {
            self.native.then_some(7.0)
        }
    }

    /// (seconds, columns solved for) as the output has them.
    fn inverse(native: bool, inv_cols: usize, inv_threads: usize) -> (f64, usize) {
        let n = 1024;
        let ones = vec![1.0; n];
        let a = Csc::new(n, (0..=n).collect(), (0..n).collect(), ones).unwrap();
        let cfg = RunCfg { inv_cols, inv_threads, block: 64, ..Default::default() };
        let mut out = Out { fields: vec![] };
        let s = Sleeper { native, solved: Mutex::new(0) };
        inverse_times(&s, &a, &cfg, &mut out);
        let field = |key: &str| out.fields.iter().find(|(k, _)| k == key).unwrap().1.clone();
        (field("inverse_s").parse().unwrap(), field("inverse_cols").parse().unwrap())
    }

    #[test]
    fn a_native_inverse_is_used_for_any_number_of_columns() {
        assert_eq!(inverse(true, 0, 1), (7.0, 1024));
        assert_eq!(inverse(true, 64, 4), (7.0, 1024));
    }

    #[test]
    fn the_copies_for_the_threads_are_not_in_the_time_of_the_inverse() {
        // 1,024 columns of 0.1 ms on 4 threads: 26 ms, and a sleep can last longer than asked.
        // One copy takes 300 ms
        let (all, columns) = inverse(false, 0, 4);
        assert_eq!(columns, 1024);
        assert!(all < 0.3, "the complete inverse took {all} s");
        let (part, columns) = inverse(false, 256, 4);
        assert_eq!(columns, 256);
        assert!(part < 0.3, "extrapolated: {part} s");
    }

    #[test]
    fn every_thread_gets_the_same_number_of_blocks() {
        assert_eq!(inverse(false, 64, 4).1, 4 * 64);
        assert_eq!(inverse(false, 256, 3).1, 6 * 64);
    }

    #[test]
    fn the_backward_error_is_that_of_the_worst_row_in_its_own_units() {
        // row 0: 2 x0 = 2, exact. Row 1, in units a million times smaller: x1 = 1 but is 1.5
        let a = Csc::new(2, vec![0, 1, 2], vec![0, 1], vec![2.0, 1e-6]).unwrap();
        assert_eq!(backward_error(&a, &[1.0, 1.0], &[2.0, 1e-6], false), 0.0);
        let error = backward_error(&a, &[1.0, 1.5], &[2.0, 1e-6], false);
        assert!((error - 0.2).abs() < 1e-12, "{error}"); // 0.5 / (1.5 + 1)
        assert_eq!(backward_error(&a, &[0.0, 0.0], &[0.0, 0.0], true), 0.0);
        assert!(backward_error(&a, &[f64::NAN, 1.0], &[2.0, 1e-6], true).is_nan());
    }

    #[test]
    fn rounding_noise_where_the_exact_amount_is_0_is_no_error() {
        let a = Csc::new(2, vec![0, 1, 2], vec![0, 1], vec![1.0, 1.0]).unwrap();
        assert!(backward_error(&a, &[1.0, 1e-30], &[1.0, 0.0], false) < 1e-29);
        assert!(backward_error(&a, &[1.0, 1e-6], &[1.0, 0.0], false) > 0.9);
    }
}
