# Building the wheels

`build.sh` builds the wheel of one platform and tests it in a fresh environment. It uploads
nothing: `.github/workflows/release.yml` runs it on every platform for a release. The wheel is
abi3: one wheel per platform serves Python 3.10 and later.

```sh
python/wheels/build.sh macos OUT           # on a Mac with Apple silicon
python/wheels/build.sh linux-aarch64 OUT   # in Docker
python/wheels/build.sh linux-x86_64 OUT    # in Docker
python/wheels/build.sh windows OUT         # in Git Bash on Windows, x86-64
```

Each run starts from nothing. It builds the committed tree (`HEAD`), not the working
tree: `git archive` copies `Cargo.toml`, `Cargo.lock`, `LICENSE`, `crates/`, `python/`,
`integrations/openlca/` and `benchmarks/solvers/` (members of the Cargo workspace) to a
temporary directory, so no database of `benchmarks/data/` ever enters a build,
and neither does a file left in the tree. The target directory and the containers are
new each time.

After the build, the script installs the wheel in a fresh environment with numpy, scipy,
pytest, threadpoolctl and mypy, runs `python/tests` and `check.py`. `check.py` imports
numpy first and factorizes a dense matrix on 4 threads, three times, while a second
thread reads the thread counts of every BLAS with threadpoolctl. It fails if numpy's
BLAS ever has another count than at the start. With a bundled OpenBLAS (Linux, Windows) it also
fails if that copy was never seen at another count than its starting one, which would
mean the solver's thread control did not find it; it tries three times before failing.

## What a run leaves behind

- The temporary directory the script names at the end, under `$TMPDIR`. On macOS it
  holds the target directory and two venvs; for Linux, the copied source and the wheel. The
  script does not delete it.
- The images Docker pulled for Linux: `quay.io/pypa/manylinux_2_28_<arch>`, more than 2 GB for each
  architecture, and the test image.
- On a Linux host, the container writes the wheel into the temporary directory as root:
  removing that directory then needs root.

## The licenses of the Rust crates

The extension is built from Rust crates under MIT, Apache-2.0, BSD-2-Clause and other
licenses; most require their notice in a binary copy. `python/LICENSES_rust.txt` holds the
license files of every crate of `Cargo.lock` that the wheels' targets or Windows
build, and every wheel and the sdist carry it in `dist-info/licenses/`. After a change
of `Cargo.lock`, write it again and commit it:

```sh
python python/wheels/rust_notices.py           # needs cargo
```

`build.sh` stops when the file does not match the lock file (`rust_notices.py --check`),
and so does a test of `python/tests` in a source tree with cargo.

## macOS

`maturin build --release` on the Mac. The extension links Accelerate and nothing else
outside the system; the script checks that with `otool -L`. The wheel bundles no library.
`PYTHON` chooses the Python of the build and of the test (`python3` by default).

## Linux

`linux.sh` runs in `quay.io/pypa/manylinux_2_28_<arch>` (glibc 2.28):

1. OpenBLAS from its release source, checked against its SHA-256, built with pthreads,
   `DYNAMIC_ARCH=1` (the kernels of every CPU of the architecture, chosen at run time)
   and `NUM_THREADS=64`.
2. Rust (the version in `rust-toolchain.toml`), maturin 1.16.0 and wheel 0.48.0.
3. `maturin build` linked to that OpenBLAS (`FASTLCA_BLAS_DIR`), without maturin's repair.
4. `auditwheel repair`, which copies OpenBLAS and the GCC runtime it needs into
   `fastlca.libs/`.
5. `fastlca/LICENSES_bundled.txt`: the license of each bundled library (OpenBLAS and the
   LAPACK in it: BSD-3-Clause; libgfortran: GPL-3.0 with the GCC Runtime Library
   Exception; libquadmath on x86-64: LGPL-2.1). The version given for a GCC runtime
   library is the AlmaLinux 8 package of the file the loader finds for OpenBLAS, which is
   the file `auditwheel` copies. The script stops on a bundled library it has no notice
   for.
6. Checks: the bundled OpenBLAS reports the version built, `DYNAMIC_ARCH`,
   `MAX_THREADS=64` and pthreads; the wheel holds the stubs, `py.typed`, the licenses and
   the notices, and no `__pycache__`.

The tests then run in a fresh `python:3.12.16-slim-trixie` container (`TEST_IMAGE`
changes it).

Why steps 3 and 4 are apart:

- The extension has no run-time path to the OpenBLAS it was linked with, and `auditwheel` bundles
  the library that the loader finds. So `LD_LIBRARY_PATH` points at the OpenBLAS of step 1.
  Otherwise the wheel would get the one of the system.
- maturin's own repair changes the extension in the target directory, and a second repair would
  start from the changed one. So only `auditwheel` repairs, and the target directory is new on
  each run.

The version of OpenBLAS is `OPENBLAS_VERSION` and `OPENBLAS_SHA256` at the top of `build.sh`, the same
as in the Windows wheel. The manylinux image is a dated tag; `MANYLINUX_TAG` names another.

`linux-x86_64` on a Mac with Apple silicon runs under emulation, and takes longer.

## Windows

`windows.sh` runs in Git Bash with the MSVC toolchain of Rust. It takes the OpenBLAS release archive
(the one CI tests with), checks its hash, and builds the wheel against it. `delvewheel` copies
`libopenblas.dll` into `fastlca.libs/` under a new name, so that it is never taken for NumPy's. The
DLL has the runtime libraries of GCC inside and imports only Windows' own, so nothing else is
bundled. `fastlca/LICENSES_bundled.txt` has the license of each part.

## Before an upload

`twine check --strict` on the wheels and the sdist (`maturin sdist`) checks the metadata
and that PyPI can render the README.
