# Monte Carlo in Brightway, with and without fastlca

`monte_carlo.py` times the same Monte Carlo draws in Brightway with each solver it can use, and
with fastlca. The scores stay the same, and so does the time to draw the random amounts.

On BAFU:2026 v2 a draw takes 6.8 ms with fastlca, 29.5 ms with UMFPACK, the fastest other solver here,
and 129.7 ms with SuperLU, which you have after `pip install bw2calc` alone.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="monte_carlo-dark.svg">
  <img alt="Milliseconds per Monte Carlo draw with each solver" src="monte_carlo.svg">
</picture>

| way | ms per draw | this / enable() | largest difference of a score from UMFPACK |
|---|---:|---:|---:|
| UMFPACK | 29.5 | 4.3 | 0e+00 |
| KLU | 38.9 | 5.7 | 3e-07 |
| SuperLU | 129.7 | 19.0 | 4e-10 |
| fastlca, enable() | 6.8 | 1.0 | 4e-16 |
| fastlca, monte_carlo() | 7.3 | 1.1 | 2e-15 |
| sampling alone | 3.1 |  |  |

300 draws, one thread of an Apple M6 (macOS). bw2calc 4.2.0, SciPy 1.18.1, scikit-umfpack 0.4.2,
PyKLU 0.2.0. Your times will differ.

- **SuperLU** is what Brightway uses after `pip install bw2calc` alone. Brightway's
  [installation page](https://docs.brightway.dev/en/latest/content/installation/index.html) has you
  add PARDISO, or UMFPACK on Apple Silicon. Compare with the one you have.
- **`enable()`** is Brightway's own loop over `next(lca)`, with fastlca as the solver.
- **`monte_carlo()`** of fastlca-brightway solves the draws in batches. It also skips the inventory
  matrix, which Brightway makes at each draw.
- **Sampling alone** draws the amounts and builds the matrices, and solves nothing.

## Run it

It takes one or two minutes. You need the BAFU:2026 database, which is free:
[its README](../../../benchmarks/data/bafu/2026-v2/README.md) says how to get it and how to make its
matrices. Then, in `integrations/brightway`:

```bash
uv sync --locked --group examples
uv run python examples/monte_carlo.py ../../benchmarks/data/bafu/2026-v2/output
```

`--graph monte_carlo.svg` draws the graph, with the name you give to `--machine`. KLU comes with the
first command, except on ARM Linux. To add UMFPACK on macOS, run these after `uv sync`, which removes
it again:

```bash
brew install suite-sparse swig
uv pip install scikit-umfpack
```

On x86-64, `uv pip install pypardiso` adds PARDISO.

## How it is measured

- One product, one impact category, 300 draws after 3 for warming up. The amounts with a lognormal
  uncertainty are drawn; the emissions and the impact factors are fixed.
- Each solver runs in a process of its own, on one thread, with the settings that Brightway gives it.
- Brightway's solvers analyze and factorize the matrix again at each draw. So this compares
  Brightway as it is, and not the libraries at their best: for that see
  [the benchmarks](../../../benchmarks/README.md).
- UMFPACK and PARDISO also refine each solution here.
- `enable()` solves each draw with GMRES when that converges, and with a factorization when not.
  `monte_carlo()` uses GMRES with the factors of the first draw. fastlca's checks are on.
- All get the same draws: the script stops if the first or the last matrix differs. The last column
  has the largest relative difference of a score from the way it names. The script stops above 1e-6.

It prints no score and no amount.

Data: Life Cycle Inventory database of the Swiss Federal Administration, BAFU:2026, obtained from
openLCA Nexus (<https://nexus.openlca.org/>), provided by GreenDelta.
