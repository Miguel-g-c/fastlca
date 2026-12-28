use fastlca::CharacterizedInterventions;
use fastlca_benchmark::workloads;
use fastlca_benchmark::{bench, matrix_stats, solvers};
use fastlca_solver::{Csc, internals};
use fastlca_test_matrices as test_matrices;

#[cfg(windows)]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

fn usage() -> ! {
    eprintln!(
        "usage:
  fastlca-benchmark gen   --profile eco|dense --n N [--seed S] [--density 0.01] --out FILE
  fastlca-benchmark stats --matrix FILE
  fastlca-benchmark import-mtx --mtx FILE.mtx --out FILE.csc
  fastlca-benchmark upstream    --matrix FILE --solver NAME [--nodes 2000] [--q 30]
  fastlca-benchmark sensitivity --matrix FILE --solver NAME [--checks 5]
  fastlca-benchmark run   --matrix FILE --solver NAME [--reps R] [--threads T (0: every core)]
                      [--inv-cols K] [--inv-threads T] [--q 32] [--block 64] [--skip-inverse]
  fastlca-benchmark solvers
  fastlca-benchmark about
Monte Carlo: run ... --mc N [--mc-sigma 0.1] [--mc-threads T]
solvers: {}, fastlca-mixed-nocheck",
        solvers::NAMES.join(" ")
    );
    std::process::exit(2)
}

fn parse(args: &[String]) -> HashMap<String, String> {
    let mut m = HashMap::new();
    let mut i = 0;
    while i < args.len() {
        let k = args[i].trim_start_matches("--").to_string();
        if i + 1 < args.len() && !args[i + 1].starts_with("--") {
            m.insert(k, args[i + 1].clone());
            i += 2;
        } else {
            m.insert(k, "1".into());
            i += 1;
        }
    }
    m
}

fn get<T: std::str::FromStr>(m: &HashMap<String, String>, k: &str, d: T) -> T {
    m.get(k).map(|v| v.parse().unwrap_or_else(|_| usage())).unwrap_or(d)
}

/// `--threads`: 1 when not given, 0 for every core (as `Options::threads`), at most
/// `Options::MAX_THREADS`. Every solver of the run gets this count.
fn threads(m: &HashMap<String, String>) -> usize {
    fastlca_solver::Options::resolve_thread_count(get(m, "threads", 1))
}

#[cfg(not(windows))]
#[allow(unsafe_code)]
fn peak_rss_bytes() -> u64 {
    #[repr(C)]
    struct Rusage {
        ru_utime: [i64; 2],
        ru_stime: [i64; 2],
        ru_maxrss: i64,
        _rest: [i64; 13],
    }
    unsafe extern "C" {
        fn getrusage(who: i32, usage: *mut Rusage) -> i32;
    }
    // SAFETY: zeros are a valid `Rusage`, and `u` is as large as the system's struct
    unsafe {
        let mut u: Rusage = std::mem::zeroed();
        getrusage(0, &mut u);
        // bytes on macOS, kilobytes elsewhere
        if cfg!(target_os = "macos") { u.ru_maxrss as u64 } else { u.ru_maxrss as u64 * 1024 }
    }
}

/// The peak of the working set: Windows has no getrusage.
#[cfg(windows)]
#[allow(unsafe_code)]
fn peak_rss_bytes() -> u64 {
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        _rest: [usize; 7],
    }
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(
            process: isize,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    // SAFETY: zeros are a valid `ProcessMemoryCounters`, and `cb` tells the call its size
    unsafe {
        let mut c: ProcessMemoryCounters = std::mem::zeroed();
        c.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) == 0 {
            return 0;
        }
        c.peak_working_set_size as u64
    }
}

fn print_stats(a: &Csc) -> String {
    let s = matrix_stats::stats(a);
    format!(
        "\"n\":{},\"nnz\":{},\"nnz_per_col\":{:.2},\"max_col_nnz\":{},\"max_row_nnz\":{},\"p99_row_nnz\":{},\"largest_scc\":{},\"n_scc\":{}",
        s.n,
        s.nnz,
        s.nnz_per_col,
        s.max_col_nnz,
        s.max_row_nnz,
        s.p99_row_nnz,
        s.largest_scc,
        s.n_scc
    )
}

fn main() {
    // Linux: glibc keeps the memory of the factors between two factorizations, for every solver
    fastlca_solver::platform::tune_allocator();
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        usage()
    }
    let m = parse(&args[2..]);
    match args[1].as_str() {
        "gen" => {
            let n: usize = get(&m, "n", 0);
            let seed: u64 = get(&m, "seed", 42);
            let a = match m.get("profile").map(String::as_str) {
                Some("eco") => test_matrices::eco(n, seed, &test_matrices::EcoParams::default()),
                Some("dense") => test_matrices::dense(n, get(&m, "density", 0.01), seed),
                _ => usage(),
            };
            let out = PathBuf::from(m.get("out").unwrap_or_else(|| usage()));
            test_matrices::write_binary(&a, &out).unwrap();
            println!("{{\"file\":\"{}\",{}}}", out.display(), print_stats(&a));
        }
        "upstream" => {
            // upstream tree with `nodes` nodes for one indicator, two ways
            let a = test_matrices::read_binary(&PathBuf::from(
                m.get("matrix").unwrap_or_else(|| usage()),
            ))
            .unwrap();
            let solver: String = m.get("solver").cloned().unwrap_or_else(|| usage());
            let nodes: usize = get(&m, "nodes", 2000);
            let q: usize = get(&m, "q", 30);
            let values = test_matrices::impacts(a.n(), q, 2000, 5);
            let imp = CharacterizedInterventions::new(q, values).unwrap();
            let mut s = solvers::make(&solver, threads(&m), &a);
            s.analyze(&a);
            s.factor(&a);
            // root: the process with the largest number of inputs (a deep supply chain)
            let root = (0..a.n()).max_by_key(|&j| a.colptr()[j + 1] - a.colptr()[j]).unwrap();
            let t1 = Instant::now();
            let intensities = workloads::impact_intensities(&a, s.as_ref(), &imp);
            let t_lam = t1.elapsed().as_secs_f64();
            let t2 = Instant::now();
            let (chk_fast, _) =
                workloads::upstream_tree(&a, root, 1.0, nodes, |j| Ok(intensities[j * q])).unwrap();
            let t_tree = t2.elapsed().as_secs_f64();
            let t3 = Instant::now();
            let (chk_slow, _) = {
                let mut total = workloads::total_impact_of_one(&a, s.as_ref(), &imp, 0);
                workloads::upstream_tree(&a, root, 1.0, nodes, |j| Ok(total(j))).unwrap()
            };
            let t_slow = t3.elapsed().as_secs_f64();
            println!(
                "{{\"intensities_all_q_s\":{t_lam:.4e},\"tree_from_intensities_s\":{t_tree:.4e},\"tree_per_node_solves_s\":{t_slow:.4e},\"rel_diff\":{:.2e}}}",
                (chk_fast - chk_slow).abs() / chk_slow.abs()
            );
        }
        "sensitivity" => {
            // gradient of one score w.r.t. all coefficients (adjoint), checked against
            // finite differences on a few coefficients
            let a = test_matrices::read_binary(&PathBuf::from(
                m.get("matrix").unwrap_or_else(|| usage()),
            ))
            .unwrap();
            let solver: String = m.get("solver").cloned().unwrap_or_else(|| usage());
            let checks: usize = get(&m, "checks", 5);
            let values = test_matrices::impacts(a.n(), 30, 2000, 5);
            let imp = CharacterizedInterventions::new(30, values).unwrap();
            let mut s = solvers::make(&solver, threads(&m), &a);
            s.analyze(&a);
            s.factor(&a);
            let root = (0..a.n()).max_by_key(|&j| a.colptr()[j + 1] - a.colptr()[j]).unwrap();
            let mut f = vec![0f64; a.n()];
            f[root] = 1.0;
            let t0 = Instant::now();
            let g = workloads::score_gradient(&a, s.as_ref(), &imp, &f, 0);
            let t_grad = t0.elapsed().as_secs_f64();
            // finite-difference checks on the largest-gradient coefficients: a central
            // difference, two refactorizations and solves. For all coefficients one each is
            // enough, since the score is known, and the pattern never changes
            let mut idx: Vec<usize> = (0..g.len()).collect();
            idx.sort_by(|&x, &y| g[y].abs().total_cmp(&g[x].abs()));
            let mut errors = vec![];
            let mut seconds = 0.0;
            for &p in idx.iter().take(checks) {
                let h = 1e-5 * a.values()[p].abs();
                let mut score_with = |delta: f64| -> f64 {
                    let mut b = a.clone();
                    b.values_mut()[p] += delta;
                    let mut x = f.clone();
                    seconds += bench::time(|| {
                        s.refactor(&b);
                        s.solve(&b, &mut x, 1, false);
                    });
                    (0..a.n()).map(|j| imp.values()[j * imp.indicators()] * x[j]).sum()
                };
                let fd = (score_with(h) - score_with(-h)) / (2.0 * h);
                errors.push((fd - g[p]).abs() / g[p].abs());
            }
            let worst = bench::largest(errors);
            let t_fd = seconds / (2 * checks) as f64;
            println!(
                "{{\"gradient_all_s\":{t_grad:.4e},\"all_by_finite_differences_est_s\":{:.4e},\"fd_check_worst_rel_err\":{worst:.2e}}}",
                t_fd * g.len() as f64
            );
        }
        "import-mtx" => {
            // e.g. a Brightway technosphere: scipy.io.mmwrite("A.mtx", lca.technosphere_matrix)
            let a =
                Csc::read_matrix_market(&PathBuf::from(m.get("mtx").unwrap_or_else(|| usage())))
                    .unwrap();
            let out = PathBuf::from(m.get("out").unwrap_or_else(|| usage()));
            test_matrices::write_binary(&a, &out).unwrap();
            println!("{{\"file\":\"{}\",{}}}", out.display(), print_stats(&a));
        }
        // for bench (benchmarks/src), so that it keeps no list of its own
        "solvers" => solvers::NAMES.iter().for_each(|name| println!("{name}")),
        // what a result file says about the program
        "about" => println!(
            "{{\"fastlca\":\"{}\",\"suitesparse\":\"{} ({})\",\"blas\":\"{}\",\"simd\":\"{}\"}}",
            env!("CARGO_PKG_VERSION"),
            solvers::suitesparse::version(),
            env!("SS_VARIANT"),
            env!("BENCHMARK_BLAS"),
            internals::simd::level_name()
        ),
        "stats" => {
            let a = test_matrices::read_binary(&PathBuf::from(
                m.get("matrix").unwrap_or_else(|| usage()),
            ))
            .unwrap();
            println!("{{{}}}", print_stats(&a));
        }
        "run" => {
            let a = test_matrices::read_binary(&PathBuf::from(
                m.get("matrix").unwrap_or_else(|| usage()),
            ))
            .unwrap();
            let cfg = bench::RunCfg {
                solver: m.get("solver").cloned().unwrap_or_else(|| usage()),
                reps: get(&m, "reps", 5),
                threads: threads(&m),
                inv_cols: get(&m, "inv-cols", 0),
                inv_threads: get(&m, "inv-threads", 1),
                q: get(&m, "q", 32),
                skip_inverse: m.contains_key("skip-inverse"),
                block: get(&m, "block", 64),
                monte_carlo_draws: get(&m, "mc", 0),
                monte_carlo_sigma: get(&m, "mc-sigma", 0.1),
                monte_carlo_threads: get(&m, "mc-threads", 1),
            };
            let mut out = bench::Out { fields: vec![] };
            if cfg.monte_carlo_draws > 0 {
                bench::monte_carlo(&a, &cfg, &mut out);
            } else {
                bench::run(&a, &cfg, &mut out);
            }
            // built with `--features profile`: the laps of the analysis and the seconds per
            // stage of the whole run
            #[cfg(feature = "profile")]
            eprint!("{}", fastlca_solver::profile::report());
            out.fields.push((
                "peak_rss_mb".into(),
                format!("{:.1}", peak_rss_bytes() as f64 / 1048576.0),
            ));
            println!("{}", out.json());
        }
        _ => usage(),
    }
}
