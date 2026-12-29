# Contributing

Bug reports, matrices that fastLCA solves badly, fixes and ideas are all welcome.

## Report a problem

Open an issue with the smallest example that shows it. A wrong answer, a solve that fails on a
valid model, and one that is slower than you expected are all worth reporting.

Many LCA databases have licenses that forbid passing them on, so don't attach a database, or a
matrix taken from one. Say which database and version it is, or make a small matrix by hand that
fails in the same way.

A security problem goes in a private report instead: see `SECURITY.md`.

## Before a large change

Open an issue first if your change touches the public interface, adds a dependency, changes the
results beyond the last bits, or gives up some accuracy, speed, memory or simplicity to gain
another.

fastLCA is specialized for the matrices of LCA and input-output analysis. A feature for other
matrices needs a measurement that shows that these don't get slower or less accurate.

## Set up

You need Rust and a BLAS with LAPACK: on macOS nothing to install, on Debian and Ubuntu
`sudo apt install libopenblas-dev`. `crates/solver/BLAS.md` has the others.

```bash
cargo test --release -- --test-threads=1     # the solver and the LCA calculations
```

For the two Python packages, with [uv](https://docs.astral.sh/uv/):

```bash
cd python             # or integrations/brightway
uv sync               # builds the extension and installs it in .venv
uv run pytest tests
```

GitHub runs the Rust tests and those of `python/` and `benchmarks/` on every pull request. If you change an
integration, run its own tests: `uv run pytest tests` in `integrations/brightway`, or
`integrations/openlca/test/olca_core.sh`.

## Before a pull request

```bash
cargo fmt --all
cargo clippy --workspace --exclude fastlca-benchmark --all-targets -- -D warnings
cargo test --release --workspace --exclude fastlca-benchmark -- --test-threads=1
```

In the folder of a Python package: `uv run ruff check`, `uv run ruff format` and `uv run ty check`.

- Add a test that fails without your change, named by what it protects.
- Add a line to `CHANGELOG.md` if users will notice the change.
- In the description, start with what changes and why, with its numbers.

## Measure a change to the solver

Compare the times and the answers of two builds, before and after. `benchmarks/README.md` says how
to set up the benchmarks and get a database. The synthetic matrices need no download, but judge a
change on real ones too.

```bash
git worktree add ../before main
(cd ../before && cargo build --release -p fastlca-benchmark)
cargo build --release -p fastlca-benchmark
cd benchmarks
uv run bench compare ../../before/target/release/fastlca-benchmark ../target/release/fastlca-benchmark
```

On macOS both checkouts need SuiteSparse: set `FASTLCA_THIRD_PARTY_DIR` to the full path of
`benchmarks/third_party` where you built it. Run no other program at the same time. A phase that
is more than 2% slower, or an answer with other bits, needs its reason in the pull request.

`compare` covers the factorization and the solves. The bits of GMRES, of the refinement and of the
Monte Carlo come from two tests that print a line for each case. Run both in the two checkouts,
into two folders, and compare the folders:

```bash
bits=/tmp/after      # /tmp/before in the other checkout
mkdir -p $bits
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1

FASTLCA_BITS_OUTPUT_FILE=$bits/solve.txt FASTLCA_BITS_GMRES_OUTPUT_FILE=$bits/gmres.txt \
FASTLCA_BITS_REFINEMENT_OUTPUT_FILE=$bits/refinement.txt \
    cargo test --release -p fastlca-solver --test bits -- --ignored --test-threads=1

cargo test --release -p fastlca --test bits -- --ignored --nocapture --test-threads=1 \
    | grep -o 'BITS.*' > $bits/monte_carlo.txt

diff -r /tmp/before /tmp/after      # prints nothing when every bit is the same
```

By contributing you agree that your work is under the license of the project, MPL-2.0.
