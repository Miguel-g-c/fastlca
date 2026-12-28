# Benchmarks

fastLCA against other sparse and dense solvers, on real LCA and input-output databases. This
folder has what you need to repeat the measurements: how to get each database, the scripts that
turn it into matrices, and the program that runs the solvers.

## Results

Five libraries on one thread of an Apple M6: fastLCA 0.1.0, UMFPACK and KLU of SuiteSparse 7.14.1,
faer 0.24.4, and the LAPACK of Accelerate, which is also the BLAS of the others that need one. Your
times will differ.

- **Default**: the settings a library has when you change nothing.
- **Fastest**: the fastest settings that are as accurate as fastLCA, with a backward error of at most
  1e-13. That can be the default. Each table chooses its own, so the settings that are fastest for
  the first result can be slower for the further ones.
- **\***: a less accurate answer, with a larger backward error.

### The first result

Analysis, factorization and one solve.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="graphs/first_result-dark.svg">
  <img alt="Time to the first result of each library on eight databases, as a multiple of the time of fastLCA" src="graphs/first_result.svg">
</picture>

| Time to the first result | settings | fastLCA | UMFPACK | KLU | faer | LAPACK |
|---|---|---:|---:|---:|---:|---:|
| BAFU:2026 v1 | default | 9.20 ms | 32.5 ms | 20.6 ms \* | 2.02 s \* | 3.57 s \* |
| | fastest | 7.96 ms | 28.9 ms | 20.8 ms | 2.03 s | 3.42 s |
| BAFU:2026 v2 | default | 10.1 ms | 38.9 ms | 28.8 ms \* | 1.98 s \* | 3.32 s \* |
| | fastest | 8.86 ms | 31.9 ms | 29.0 ms | 1.99 s | 3.39 s |
| EXIOBASE 3.8.2 | default | 1.26 s | 4.31 s | 40.0 s | 5.87 s | 1.75 s |
| | fastest | 593 ms | 3.11 s | 40.0 s | 5.87 s | 1.75 s |
| EXIOBASE 3.11.2 | default | 1.04 s | 3.03 s | 36.8 s | 5.07 s | 1.75 s |
| | fastest | 497 ms | 2.90 s | 36.5 s | 5.07 s | 1.75 s |
| USEEIO 2.6.0 | default | 796 µs | 3.11 ms | 4.26 ms | 1.88 ms | 399 µs |
| | fastest | 695 µs | 1.79 ms | 4.23 ms | 1.88 ms | 399 µs |
| Cornerstone EEIO 1.0.0 | default | 745 µs | 2.94 ms | 3.79 ms | 1.77 ms | 452 µs |
| | fastest | 637 µs | 1.68 ms | 3.78 ms | 1.77 ms | 452 µs |
| USLCI 2026.09 | default | 159 µs | 316 µs | 79.4 µs | 2.45 ms \* | 11.5 ms \* |
| | fastest | 150 µs | 256 µs | 73.9 µs | 2.49 ms | 11.9 ms |
| Federal LCA Commons 2026.11 | default | 237 µs | 571 µs | 164 µs | 4.33 ms \* | 54.3 ms \* |
| | fastest | 223 µs | 495 µs | 108 µs | 4.46 ms | 56.6 ms |

<details>
<summary>The fastest settings of each library</summary>

- BAFU:2026 v1: `fastlca-mixed`, `umfpack-symmetric-irstep1`, `klu-refined`, `faer-refined`, `lapack-refined`
- BAFU:2026 v2: `fastlca-mixed`, `umfpack-symmetric-irstep1`, `klu-refined`, `faer-refined`, `lapack-refined`
- EXIOBASE 3.8.2: `fastlca-mixed`, `umfpack-unsymmetric-irstep0`, `klu`, `faer`, `lapack`
- EXIOBASE 3.11.2: `fastlca-mixed`, `umfpack-symmetric-irstep0`, `klu-unscaled`, `faer`, `lapack`
- USEEIO 2.6.0: `fastlca-mixed`, `umfpack-unsymmetric-irstep0`, `klu-unscaled`, `faer`, `lapack`
- Cornerstone EEIO 1.0.0: `fastlca-mixed`, `umfpack-unsymmetric-irstep0`, `klu-unscaled`, `faer`, `lapack`
- USLCI 2026.09: `fastlca-f64-nocheck`, `umfpack-symmetric-irstep0`, `klu-unscaled`, `faer-refined`, `lapack-refined`
- Federal LCA Commons 2026.11: `fastlca-f64-nocheck`, `umfpack-symmetric-irstep0`, `klu-unscaled`, `faer-refined`, `lapack-refined`

</details>

### Each further result

One more solve with the same factors.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="graphs/further_results-dark.svg">
  <img alt="Time for each further result of each library on eight databases, as a multiple of the time of fastLCA" src="graphs/further_results.svg">
</picture>

| Time for each further result | settings | fastLCA | UMFPACK | KLU | faer | LAPACK |
|---|---|---:|---:|---:|---:|---:|
| BAFU:2026 v1 | default | 310 µs | 1.64 ms | 167 µs \* | 10.2 ms \* | 60.3 ms \* |
| | fastest | 195 µs | 805 µs | 380 µs | 20.6 ms | 122 ms |
| BAFU:2026 v2 | default | 330 µs | 1.82 ms | 201 µs \* | 10.0 ms \* | 55.2 ms \* |
| | fastest | 220 µs | 786 µs | 457 µs | 20.0 ms | 114 ms |
| EXIOBASE 3.8.2 | default | 6.32 ms | 164 ms | 19.9 ms | 17.6 ms | 34.8 ms |
| | fastest | 6.32 ms | 27.9 ms | 19.9 ms | 17.6 ms | 34.8 ms |
| EXIOBASE 3.11.2 | default | 5.54 ms | 151 ms | 18.2 ms | 15.6 ms | 34.7 ms |
| | fastest | 5.54 ms | 25.3 ms | 18.2 ms | 15.6 ms | 34.7 ms |
| USEEIO 2.6.0 | default | 16.0 µs | 316 µs | 36.6 µs | 27.5 µs | 37.9 µs |
| | fastest | 15.1 µs | 50.3 µs | 36.5 µs | 27.5 µs | 37.9 µs |
| Cornerstone EEIO 1.0.0 | default | 15.3 µs | 288 µs | 33.7 µs | 26.0 µs | 36.9 µs |
| | fastest | 14.4 µs | 46.3 µs | 33.6 µs | 26.0 µs | 36.9 µs |
| USLCI 2026.09 | default | 16.2 µs | 29.0 µs | 5.21 µs | 63.0 µs \* | 537 µs \* |
| | fastest | 9.83 µs | 6.25 µs | 5.21 µs | 132 µs | 1.09 ms |
| Federal LCA Commons 2026.11 | default | 26.2 µs | 48.2 µs | 9.62 µs | 102 µs \* | 2.50 ms \* |
| | fastest | 14.6 µs | 9.67 µs | 9.42 µs | 212 µs | 5.06 ms |

<details>
<summary>The fastest settings of each library</summary>

- BAFU:2026 v1: `fastlca-f64-nocheck`, `umfpack-symmetric-irstep1`, `klu-refined`, `faer-refined`, `lapack-refined`
- BAFU:2026 v2: `fastlca-f64-nocheck`, `umfpack-symmetric-irstep1`, `klu-refined`, `faer-refined`, `lapack-refined`
- EXIOBASE 3.8.2: `fastlca-f64`, `umfpack-symmetric-irstep0`, `klu`, `faer`, `lapack`
- EXIOBASE 3.11.2: `fastlca-f64`, `umfpack-symmetric-irstep0`, `klu-unscaled`, `faer`, `lapack`
- USEEIO 2.6.0: `fastlca-f64-nocheck`, `umfpack-symmetric-irstep0`, `klu-unscaled`, `faer`, `lapack`
- Cornerstone EEIO 1.0.0: `fastlca-f64-nocheck`, `umfpack-symmetric-irstep0`, `klu-unscaled`, `faer`, `lapack`
- USLCI 2026.09: `fastlca-f64-nocheck`, `umfpack-symmetric-irstep0`, `klu`, `faer-refined`, `lapack-refined`
- Federal LCA Commons 2026.11: `fastlca-f64-nocheck`, `umfpack-symmetric-irstep0`, `klu-unscaled`, `faer-refined`, `lapack-refined`

</details>

The analysis and the factorization are the best of 5 repetitions for BAFU, of 3 for EXIOBASE (1 for
KLU) and of 41 for the others. A solve is the best of 10 or more. [What is measured](#what-is-measured) explains the names of the settings. The credits of the databases
are in [their READMEs](#the-databases).

## Set up

In this folder, with Rust, [uv](https://docs.astral.sh/uv/) and SuiteSparse (two of the solvers):

```bash
# macOS (needs cmake and the Xcode command line tools)
bash build_suitesparse.sh

# Debian and Ubuntu
sudo apt install libopenblas-dev libsuitesparse-dev

# every system
uv sync --all-groups
```

The groups are `exiobase` (pymrio, which downloads EXIOBASE), `workbooks` (fastexcel, which reads
the Excel files of USEEIO and BAFU) and `dev` (the linters and pytest).

For Windows and other BLAS libraries, see the top of `solvers/build.rs`. MKL adds its PARDISO to
the solvers.

## A first result

USEEIO is small and free:

```bash
uv run bench data fetch useeio/2.6.0
uv run bench data build useeio/2.6.0
uv run bench run useeio/2.6.0 --quick
uv run bench report results/<file>.jsonl      # `run` prints the name
```

`run` first builds the program. `--quick` runs fastLCA and UMFPACK once: for numbers to publish,
leave it out, and close every other program first. [CLI.md](CLI.md) has more examples.

## The databases

`uv run bench data list` shows them all, their size, and which are ready.

| dataset | what | how to get it |
|---|---|---|
| [`useeio/2.6.0`](data/useeio/2.6.0/README.md) | input-output, United States | `fetch` |
| [`cornerstone/1.0.0`](data/cornerstone/1.0.0/README.md) | input-output, United States | `fetch` |
| [`exiobase/3.8.2`](data/exiobase/3.8.2/README.md) | input-output, world | `fetch` |
| [`exiobase/3.11.2`](data/exiobase/3.11.2/README.md) | input-output, world | `fetch`, if the license covers you |
| [`uslci/2026.09`](data/uslci/2026.09/README.md) | processes, United States | in a browser |
| [`lca-commons/2026.11`](data/lca-commons/2026.11/README.md) | processes, United States | in a browser |
| [`bafu/2026-v1`](data/bafu/2026-v1/README.md) | processes, Switzerland | in a browser, after accepting terms |
| [`bafu/2026-v2`](data/bafu/2026-v2/README.md) | processes, Switzerland | in a browser, after accepting terms |
| `synthetic/...` | [small](data/synthetic/process-5000/README.md) and [large](data/synthetic/process-20000/README.md) process-like, [dense](data/synthetic/dense-5000/README.md) | nothing to get |

Each README has the license and how the matrix is made. `build` checks every matrix, and compares
it with published results where there are some.

## Your own matrix

This is also the way to measure a database whose license keeps it on your machine, such as
ecoinvent. Write the technosphere matrix with SciPy, for example from Brightway, and convert it:

```python
scipy.io.mmwrite("mine.mtx", lca.technosphere_matrix)
```

```bash
cargo run --release -p fastlca-benchmark -- import-mtx --mtx mine.mtx --out mine.csc
uv run bench run --matrix mine.csc
```

## What is measured

`--workload` chooses one or more:

| workload | what |
|---|---|
| `solve` (default) | analysis, factorization, refactorization with the same pattern, one solve, 32 solves at once, memory |
| `inverse` | every column of the inverse, from the factors. The time of about 512 columns is extrapolated, unless `--inverse-columns` says more |
| `monte-carlo` | a refactorization and a solve for each draw, with new values for every entry |
| `upstream` | a tree of 2,000 suppliers: a solve for each, or all from the intensities |
| `sensitivity` | the effect of every exchange on one score: from two solves, or with a refactorization and a solve for each |

A solver with its default settings has the plain name of its library: `umfpack`, `klu`, `faer`, `lapack`
and, with MKL, `pardiso`. For fastLCA it is `fastlca-f64`. The other names are other settings:

| solver | settings |
|---|---|
| `fastlca-f64-nocheck` | the solves are not checked |
| `fastlca-mixed` | factors in single precision, solves refined in double |
| `umfpack-symmetric-irstep0`, `-irstep1` | UMFPACK's symmetric strategy, with at most 0 or 1 steps of refinement (2 by default) |
| `umfpack-unsymmetric-irstep0`, `-irstep1` | the unsymmetric strategy, in the same way |
| `klu-unscaled` | no scaling of the rows, and no check of the input |
| `...-refined` | one step of refinement after each solve, for the libraries that have none |

`bench chart` compares the libraries with their default settings, and with the fastest ones whose
backward error is at most 1e-13. fastLCA refines to this level when a solve fails its check.

- The backward error is the largest |b - A x| / (|A| |x| + |b|) of the rows. Rows with nothing but
  rounding noise are measured against the largest |x|, as UMFPACK and MUMPS do (Arioli, Demmel and
  Duff, 1989).
- Every measurement is a process of its own, and every solver gets the same `--threads`, its BLAS
  included. KLU runs on one whatever you ask for, and so do the solves of UMFPACK.
- `report` shows the best time, and divides it by the time of `fastlca-f64` with the same threads.
- A solver that fails, takes longer than `--timeout` or needs too much memory stays in the table
  with the reason.
- A result file has times, memory, counts and relative errors. It has no value of the database, so
  you can share it where the license allows publishing results. `report` prints the credits.

## Compare two builds

To see if a change makes the solver slower or changes an answer, build the program in two
checkouts and time them in turns:

```bash
uv run bench compare ../../before/target/release/fastlca-benchmark ../target/release/fastlca-benchmark
```

It prints the ratio of the times for each phase, and whether the answers have the same bits. Exit
code 1 means other bits or a failed solve, and 3 that a phase is more than 2% slower.
[CONTRIBUTING.md](../CONTRIBUTING.md) says when to use it.

## Add a database

Make a folder `data/<database>/<version>/` with a README and a `pipeline.py`: a `DATASET` with
the source, the license and the checksums of the files, and a function `build` that returns the
matrices. `data/useeio/2.6.0/pipeline.py` is a short example.
