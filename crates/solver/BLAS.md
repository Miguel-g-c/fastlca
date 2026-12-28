# Linking a BLAS

The dense kernels call a CBLAS and LAPACK that the crate does not contain. Its build
script links one, chosen by environment variables when the crate is built.

## The default per system

- macOS: Accelerate, part of the system. Nothing to install.
- Debian and Ubuntu: `sudo apt install libopenblas-dev`. Its `libopenblas.so` is the
  threaded (pthreads) OpenBLAS.
- Fedora: `sudo dnf install openblas-devel`, and build with `FASTLCA_BLAS_LIBS=openblasp`.
  Fedora's `libopenblas.so` is the serial OpenBLAS: it links and works, but the BLAS
  runs on one thread whatever the solver asks for. `openblasp` is the pthreads build,
  `openblaso` the OpenMP one.
- Windows: no system BLAS. Take the release archive of OpenBLAS
  (`OpenBLAS-<version>-x64.zip` on its GitHub releases page), build with
  `FASTLCA_BLAS_DIR=<archive>\lib`, and put `<archive>\bin` on `PATH` when the program
  runs.

When the library is not found, the link fails with:

- `rust-lld: error: unable to find library -lopenblas` on x86-64 Linux, where rust-lld
  is the default linker since Rust 1.90;
- `/usr/bin/ld: cannot find -lopenblas: No such file or directory` where GNU ld links
  (the other Linux targets, ARM64 among them);
- `ld: library 'openblas' not found` on macOS.

## The variables

- `FASTLCA_BLAS` names the library: `accelerate` (macOS, the default there), `openblas`
  (the default elsewhere; on macOS Homebrew's, looked for in
  `/opt/homebrew/opt/openblas/lib`, so an Intel Mac also sets
  `FASTLCA_BLAS_DIR=/usr/local/opt/openblas/lib`), `mkl` and `blis` (Linux and Windows
  only; on Linux `mkl_rt`, and `blis` with `lapack`; on Windows the names are in
  `build.rs`), or `none`.
- `FASTLCA_BLAS_DIR` is a directory the linker searches. On Linux and macOS the executables
  of this crate (its tests) also get it as their run-time path; other programs do not
  (see below).
- `FASTLCA_BLAS_LIBS` replaces the library names, separated by commas, on every system:
  `FASTLCA_BLAS_LIBS=openblasp`. Set `FASTLCA_BLAS` to the family of the library it names: the
  kind decides whether the thread control is compiled (not with `accelerate`), which
  thread functions Windows links, and on macOS the Homebrew directory.
  `FASTLCA_BLAS_LIBS=openblas` alone on macOS keeps the kind `accelerate`, adds no
  directory and turns the thread control off.
- `FASTLCA_BLAS_DLL_DIR` (Windows): the directory of the DLLs, default `<FASTLCA_BLAS_DIR>\..\bin`,
  or `FASTLCA_BLAS_DIR` itself when there is no `bin` beside it. It is written to
  `fastlca_blas_dll_dir.txt` in the target directory, for scripts that start the executables.

With `FASTLCA_BLAS=none` the other three variables have no meaning, and the build stops if
one is set. A `FASTLCA_BLAS_LIBS` that names no library stops it too.

The build scripts of crates that depend on this one directly read the choice as
`DEP_FASTLCA_BLAS_KIND`, `DEP_FASTLCA_BLAS_LIBS` (separated by `;`) and
`DEP_FASTLCA_BLAS_DIR`.

MKL and BLIS are not built by the continuous integration of this crate. 64-bit integer
(ILP64) libraries are not supported: the solver passes 32-bit integers. Fedora's
`openblas64`, `openblasp64` and `openblaso64` export the same names as the 32-bit ones,
so naming one of them links, and the calls then read wrong arguments.

## The run-time path

With `FASTLCA_BLAS_DIR` the program links, but on Linux it may not start:

```text
error while loading shared libraries: libopenblas.so.0: cannot open shared object file: No such file or directory
```

Cargo gives the run-time path of a build script to the executables of its own crate
only. A program that depends on this crate sets the loader path when it runs
(`LD_LIBRARY_PATH` on Linux, `DYLD_LIBRARY_PATH` on macOS, `PATH` on Windows), or
writes the directory into its executable with these lines in its own build script
(Linux and macOS):

```rust,no_run
fn main() {
    if let Ok(dir) = std::env::var("DEP_FASTLCA_BLAS_DIR") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
}
```

`DEP_FASTLCA_BLAS_DIR` reaches only a direct dependent; a program that gets the solver
through another crate reads `FASTLCA_BLAS_DIR` instead.

## `FASTLCA_BLAS=none`

The build script then prints no link flag and no search path, on every system. It is for
a program that links its own CBLAS and LAPACK (a static OpenBLAS, a vendor library, the
`blas-src` and `lapack-src` crates), or that already holds a BLAS in its process: two
copies in one process would send the calls to one and the thread control to the other.

The program must provide, with 32-bit integers: `cblas_dgemm`, `cblas_sgemm`,
`cblas_dtrsm`, `cblas_strsm`, `cblas_dgemv`, `dgetrf_` and `sgetrf_`. Without them an
executable fails to link, with undefined symbols (`undefined reference to 'cblas_dgemm'`
from GNU ld). On Linux a shared library (a `cdylib`, such as a Python extension) builds
without them, and fails when it is loaded (`undefined symbol: cblas_sgemm`); on macOS it
fails to link. Two ways that work:

- the provider crates, for example `blas-src` and `lapack-src` with their `openblas`
  feature, `openblas-src` with its `system` feature (the installed OpenBLAS; without it
  OpenBLAS is built from source), and `extern crate blas_src; extern crate lapack_src;`
  in the program;
- with a GNU-style linker (Linux, macOS, MinGW), a link argument in the program's build
  script: `println!("cargo:rustc-link-arg=-lopenblas");`. A `cargo:rustc-link-lib` there
  does not do on Linux: it comes before this crate on the link line, and GNU ld with
  `--as-needed` (Ubuntu's default) drops a library that nothing before it uses. MSVC's
  linker does not depend on the order: there `cargo:rustc-link-lib` is the way.

## The thread control

Where its own threads already run in parallel, the solver holds the BLAS to one thread,
and gives it more on the big fronts. On Linux and macOS it finds the thread functions of
OpenBLAS, MKL or BLIS by name in the loaded libraries, so this needs a BLAS linked as a
shared library. With a static BLAS, or a BLAS without these functions, the BLAS uses its own
setting (`OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`). Accelerate has no control: it decides on
its own, and with it the control is compiled out.

On Windows the crate links the thread functions of the BLAS that `FASTLCA_BLAS` names, so the
library has to have them, and there is no control with `none`. Another copy of the same BLAS in
the process, such as NumPy's OpenBLAS, keeps its own setting. The tests cover this with OpenBLAS
only.

MKL has a setting per thread. A pthreads build of OpenBLAS has one for the whole process: while any solver
thread holds the BLAS to one thread, every BLAS call of the process runs on one, and when
the last one lets go the count goes back to what the solver read when it first took the
BLAS. OpenBLAS's `openblas_set_num_threads_local` (0.3.27 and later) is not per thread
either: it calls the process-wide setter, so the solver does not use it.

The solver leaves an OpenMP build of OpenBLAS alone (Homebrew's, or
`libopenblas-openmp-dev` on Debian and Ubuntu; `openblas_get_parallel()` tells the
builds apart). Such a build takes its count from OpenMP at each call: `OMP_NUM_THREADS`,
else the cores, or what the calling thread set with `omp_set_num_threads` (inside an
OpenMP parallel region: one). So every BLAS call of the solver runs on OpenMP's count
and not on the solver's thread count: a big front gets all the cores even when the
solver was given one thread, and each of the solver's worker threads that calls the BLAS
gets an OpenMP team of its own. Set `OMP_NUM_THREADS` to the thread count the solver
gets (1 for a solver on one thread).

The solver does not set the count of such a build, because OpenBLAS doesn't support it. Before
0.3.34 the build ignores the count. From 0.3.34 it splits a product that many ways, whatever the
OpenMP team of the calling thread, and a call whose team is smaller than the split never
returns.

The control treats BLIS as process-wide too, which is right up to BLIS 0.9. From 1.0 BLIS keeps the
count per thread, unless it is built with `BLIS_DISABLE_TLS`, and a new thread starts at
`BLIS_NUM_THREADS` (1 without it). So with BLIS 1.0 and later a count the solver sets reaches
only the thread that sets it.

## One version per program

The crate declares `links = "fastlca_blas"`, so one program can hold only one version of
it. The key also lets a program replace the build script with a cargo configuration, in
`.cargo/config.toml`:

```toml
[target.x86_64-unknown-linux-gnu.fastlca_blas]
rustc-link-search = ["/opt/openblas/lib"]
rustc-link-lib = ["dylib=openblas"]
rustc-env = { FASTLCA_BLAS_KIND = "openblas" }
kind = "openblas"
```

`rustc-env` is for the tests of this crate. On Windows and with Accelerate the thread control also
needs `rustc-cfg = ['fastlca_blas_kind="openblas"']`, with the name of your BLAS.
