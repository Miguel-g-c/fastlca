<h1 align="center"><img alt="fastLCA" src="assets/banner.svg"></h1>

<p align="center">
  <a href="https://crates.io/crates/fastlca"><img alt="Version on crates.io" src="https://img.shields.io/crates/v/fastlca.svg"></a>
  <a href="https://pypi.org/project/fastlca/"><img alt="Version on PyPI" src="https://img.shields.io/pypi/v/fastlca.svg"></a>
  <a href="https://doi.org/10.5281/zenodo.25771840"><img alt="DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.25771840.svg"></a>
</p>

<p align="center">
  <b>Rust documentation</b>:
  <a href="https://docs.rs/fastlca/latest/fastlca/">fastlca</a>
  -
  <a href="https://docs.rs/fastlca-solver/latest/fastlca_solver/">fastlca-solver</a>
</p>

A fast sparse solver for life cycle assessment (LCA) and input-output models, written in Rust,
with a Python package.

- **Made for these matrices.** Every process makes a product and uses a few others. The solver
  relies on that structure: it orders the supply chain first, and factorizes only the part where
  processes need each other.
- **Checked answers.** Solves are checked against the matrix. If an answer can't be trusted you
  get an error, not a number.
- **Fast where LCA programs spend their time.** One result, many results, Monte Carlo, upstream trees
  and sensitivities.

## Python

```sh
pip install fastlca
```

```python
import numpy as np
import scipy.sparse as sp

import fastlca

# 1 kg of steel takes 2 kWh of power, and 1 kWh of power takes 0.1 kg of steel
A = sp.csc_matrix(np.array([[1.0, -0.1], [-2.0, 1.0]]))
demand = np.array([1.0, 0.0])  # 1 kg of steel

solve = fastlca.factorized(A)  # factorize once
x = solve(demand)  # then solve as often as you need
assert np.allclose(x, [1.25, 2.5])
```

[More about the Python package](python/README.md)

## Rust

```sh
cargo add fastlca
```

[`fastlca`](crates/lca/README.md) has the LCA calculations: impact intensities, sensitivities and
Monte Carlo. [`fastlca-solver`](crates/solver/README.md) is the solver alone. Both need a BLAS:
macOS has one, and [BLAS.md](crates/solver/BLAS.md) says how to get it elsewhere.

## Benchmarks

fastLCA against four other libraries, each with its default settings and with its fastest settings that
are as accurate as fastLCA:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/graphs/summary-dark.svg">
  <img alt="Time of each library as a multiple of the time of fastLCA, on four databases" src="benchmarks/graphs/summary.svg">
</picture>

One thread of an Apple M6 with Accelerate. Of the libraries that are as accurate, fastLCA is the fastest on
BAFU and EXIOBASE. On USEEIO, a small and nearly dense table, LAPACK gets to the first result sooner. On
the LCA Commons, a small process database, KLU is faster.

[`benchmarks/`](benchmarks/README.md) has the numbers, more databases, and what you need to repeat the
measurements.

Data: Life Cycle Inventory database of the Swiss Federal Administration, BAFU:2026, obtained from
[openLCA Nexus](https://nexus.openlca.org/), provided by GreenDelta.
[EXIOBASE 3.8.2](https://doi.org/10.5281/zenodo.5589597), EXIOBASE consortium.
[USEEIO](https://doi.org/10.5281/zenodo.17457336) v2.6.0-phoebe-23, US EPA.
[Federal LCA Commons](https://www.lcacommons.gov), merged repository of 2026-11-06.

## Scope

fastLCA is not a general sparse solver. It expects the matrix of an LCA database or an input-output
table. On another matrix expect a checked answer that may be slow, or an error.

## Unofficial integrations

For tests and benchmarks, [Brightway](integrations/brightway/README.md) and
[openLCA](integrations/openlca/README.md) can solve with fastLCA.

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) says how to report a problem and how to work on the code. If you use
fastLCA in your research, please cite it: [CITATION.cff](CITATION.cff).

License: [MPL-2.0](LICENSE).
