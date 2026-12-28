# Instructions for agents

fastLCA is a sparse solver for the matrices of life cycle assessment (LCA) and input-output
analysis, with the LCA calculations on top of it. It is built to run inside LCA programs and
Python workflows, where people base decisions on its numbers. So a reliable answer comes
first, then a library that is simple to use and to maintain, then speed and memory.

## Principles

- **Specialized, not general.** Claim only what was measured on LCA and input-output
  matrices. Where the code has to branch, it branches on the structure of the matrix, so
  that it also holds for a database nobody here has seen.
- **Speed never comes from accuracy.** It comes from algorithms and memory use. A faster
  path is as accurate as the one it replaces. For a new tolerance or threshold, follow what
  LAPACK, UMFPACK, SuperLU or MUMPS do, and prefer a round number that can be cited.
- **Everything can be defended in a review** by a numerical analyst. Every constant has a
  reason, and every rule holds for any matrix of this kind, on any machine.
- **Evidence before mechanism.** A new option, cache or code path needs a measurement on
  valid models and a real program that would use it. Decide what counts as a gain before you
  measure, and confirm it on several databases and random seeds, because a gain on one is
  often noise. "Nothing to build" is a good result of a study.
- **Configuration is an argument.** The program that calls the libraries passes every
  setting. They read no environment variable.

## When to ask

Other programs depend on the interface and on the results. So bring these to the
maintainers before you build them, with the numbers, the cost of each option and your
recommendation:

- a trade-off between accuracy, speed, memory and simplicity
- a change to the public interface, or to the results beyond the last bits
- a new dependency

Decide the rest yourself, and give the reason in the pull request.

## Code

- Names say what a thing is or does, in every scope, with no abbreviation that needs a
  comment.
- `cargo fmt` formats the code, with the settings of `rustfmt.toml`.
- In every Python project (`python/`, `integrations/brightway/`, `benchmarks/`), uv runs the
  tools: `uv run ruff check`, `uv run ruff format`, `uv run ty check`.
- A new dependency has to pass `cargo deny check` (`deny.toml`): its license, its source and
  its security advisories.
- Clippy runs with warnings as errors, and its settings are in the root `Cargo.toml`. An
  `allow` in the code has its reason beside it. A fix that Clippy proposes for a kernel can
  change its speed: check it like any other change.
- One concern per file, about 1,000 lines at most.
- Inner layers don't know the outer ones: `crates/solver`, then `crates/lca`, then `python/`,
  then `integrations/` and `benchmarks/`. This holds for comments too. The solver's don't
  mention the LCA crate, Python or openLCA.
- A comment gives the context and the reason, what the code can't show. History, pull
  request numbers and measurements go in the pull request.
- A test is named by what it protects. Break the code once to see a new test fail.
- A change that users notice gets a line in `CHANGELOG.md`.
- Documents and pull requests use US spelling and start with the main point and its number.
- Documents and comments are for someone who sees the repository for the first time. They say what
  is there: not what was there before, what is absent, how something was found, or when.
- The integrations are unofficial, for tests and benchmarks, and are never published on an index.

## Checking a change

`CONTRIBUTING.md` has the commands: format, lints, tests, the bits of the answers, and
`bench compare`, which times two builds in turns.

Code that is only moved or renamed changes no bit. The factorization changes none either,
unless that is the point of the change and the pull request says why. GMRES may move the
last bits, but its answers may not get less accurate. A phase that gets more than 2% slower
is a trade-off to bring up.

- Time on a quiet machine, one timing at a time. A build, a test or another agent working
  beside it spoils the result.
- Against another solver, use the same number of threads in every stage, BLAS included.
  Where only fastLCA can use threads, show both comparisons and say why they differ.
- Show the other solver with its default settings, and with the fastest ones that are as accurate
  as fastLCA. Compare the backward errors to know which these are.
- Copy every number from the raw output, and say what is divided by what. If you did not
  isolate the cause of an effect, write "cause not found".

## Data

`benchmarks/data/` holds pipelines, and git ignores the databases they download. Many of these
have licenses that forbid passing them on:

- Never commit, print or upload their content, or an amount, a sum or a score taken from it.
- Timings, accuracies and counts can be published, with credit to the authors as the README of each
  database says.
- Results are not committed: they depend on the machine.

## Traps

- A call to the BLAS from code that may run on the threads of a factorization holds the BLAS to
  one thread (`blas_threads::hold_to_one_thread`). Without it every one of these threads starts
  as many again with OpenBLAS or MKL. Accelerate hides the mistake.
- Factors made on first need, inside a `OnceLock` that other solves wait on, are made with
  `Threads::on_own_threads`. On the threads of the factorization they can wait for themselves
  forever. `crates/solver/tests/nesting.rs` makes them from another thread pool: add yours.
- After a change to how the solver links its BLAS, run `crates/solver/tests/linking/check.sh`. The
  continuous integration doesn't.
