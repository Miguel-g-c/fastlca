# fastlca-openlca

An unofficial integration, to show [openLCA](https://www.openlca.org) solving with fastLCA. It is tested on
Linux only.

It is a native library with the JNI functions of openLCA's own, `olca-native` (the Java class
`org.openlca.julia.Julia`), so openLCA needs no change. The sparse calls go to the fastLCA solver,
and the dense ones to the BLAS and LAPACK it links ([BLAS.md](../../crates/solver/BLAS.md)).

## Upstream trees

An upstream tree with many nodes, as in the Excel export, needs a solve for each process in it.
[The comparison](examples/README.md) has the numbers, and a script to repeat it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="examples/upstream_tree-dark.svg">
  <img alt="Seconds for ten upstream trees with UMFPACK and with fastLCA" src="examples/upstream_tree.svg">
</picture>

Data: Life Cycle Inventory database of the Swiss Federal Administration, BAFU:2026, obtained from
openLCA Nexus (<https://nexus.openlca.org/>), provided by GreenDelta.

## Build

```bash
cargo build --release -p fastlca-openlca     # target/release/libfastlca_openlca.so, .dylib on macOS
```

It needs what the solver needs: Rust, and on Linux OpenBLAS (`libopenblas-dev`).

## Install in openLCA

openLCA 2.7 looks for native libraries in the folder `olca-native/0.0.1/<arch>` of its
workspace (`~/openLCA-data-1.4`), then of its install folder. `<arch>` is `arm64` or `x64`,
and has to be the one of the Java machine. Put the library there, with this
`olca-native.json` beside it:

```json
{ "modules": ["blas", "umfpack"], "libraries": ["libfastlca_openlca.so"] }
```

- `"umfpack"` has to be in `"modules"`: without it openLCA never makes a sparse call.
- `"libraries"` is loaded in this order. A folder that brings its own OpenBLAS lists
  `["libgfortran.so.5", "libopenblas.so.0", "libfastlca_openlca.so"]`. On macOS it is
  `["libfastlca_openlca.dylib"]`.
- With MKL installed (a folder `olca-mkl-<arch>_v1`), openLCA uses MKL and never loads this
  library.

## Environment variables

openLCA passes no settings to its native library, so this one reads them from the environment. Each is
read once. A value that a variable doesn't take makes the calls throw, and the
message says what it takes. The `FASTLCA_NO_` variables take no value: they count when set, even
to 0.

| variable | what it does |
|---|---|
| `FASTLCA_PRECISION` = mixed | factors in single precision, solves refined in double |
| `FASTLCA_NO_GMRES` | `umfSolve` always factorizes; it tries GMRES first on a new matrix otherwise |
| `FASTLCA_CHECK` = 0 | solves are not checked |
| `FASTLCA_CHECK_TOLERANCE` = a number | the backward error a solve has to reach, 1e-10 by default |
| `FASTLCA_ONE_SHOT_SOLVE_THREADS` = a count | threads of `umfSolve`, 1 by default; 0 for every core |
| `FASTLCA_ANALYSIS_THREADS` = a count | threads of the symbolic analysis, every core by default |
| `FASTLCA_TUNE_ALLOCATOR` = 1 | Linux: glibc keeps freed memory, for the whole process |
| `FASTLCA_NO_BLAS_THREAD_CONTROL` | the solver leaves the thread count of the BLAS alone |

`fastlcaSetCheck` and `fastlcaSetCheckTolerance`, declared in
[Julia.java](java/org/openlca/julia/Julia.java), set the check from Java.

## What is different from openLCA's library

A singular matrix throws a `RuntimeException` in the sparse calls and in
`createDenseFactorization`, where openLCA's library returns infinities. The dense `solve` and
`invert` return LAPACK's code, as openLCA's library does. During a factorization the solver sets
the thread count of a pthreads OpenBLAS, which is one for the whole process.

## Tests

```bash
cargo test -p fastlca-openlca                    # the arguments and the settings
integrations/openlca/test/olca_core.sh           # openLCA's tests, in a Linux container
```

The second needs Docker and network access. It builds the library from the last commit and
runs the test suites of `olca-core` and `olca-native` at pinned commits, then
`SparseCheck.java`, which solves larger sparse systems. `test/expected.txt` lists what has to
pass, and the one test that fails with openLCA's own library too.
