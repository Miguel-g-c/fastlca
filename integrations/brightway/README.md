# fastlca-brightway

An unofficial integration, for tests and benchmarks: it makes
[Brightway](https://docs.brightway.dev)'s `bw2calc` solve with [fastlca](../../python/README.md). You
call `enable()` once, and your code stays as it is.

## Install

It needs Python 3.11 or later, bw2calc 4.2 or a later 4.x, and `fastlca`. From GitHub:

```sh
pip install "fastlca-brightway @ git+https://github.com/Miguel-g-c/fastlca#subdirectory=integrations/brightway"
```

Or from a copy of the repository, which also builds `fastlca` (it needs Rust, and a BLAS outside macOS):

```sh
pip install ./python ./integrations/brightway
```

## Use

```python
import bw2calc as bc
import bw_processing as bwp
import numpy as np

import fastlca_brightway

# 1 kg of steel (id 101) takes 2 kWh of power (id 102) and emits 1.5 kg of CO2 (id 1);
# 1 kWh of power takes 0.1 kg of steel and emits 0.5 kg. The method counts CO2 as 1.
package = bwp.create_datapackage()
for matrix, entries, values in [
    ("technosphere_matrix", [(101, 101), (102, 101), (102, 102), (101, 102)], [1, -2, 1, -0.1]),
    ("biosphere_matrix", [(1, 101), (1, 102)], [1.5, 0.5]),
    ("characterization_matrix", [(1, 0)], [1.0]),
]:
    indices = np.array(entries, dtype=bwp.INDICES_DTYPE)
    package.add_persistent_vector(matrix=matrix, indices_array=indices, data_array=np.array(values))

fastlca_brightway.enable()  # bw2calc now solves with fastlca
lca = bc.LCA({101: 1}, data_objs=[package])
lca.lci()
lca.lcia()
assert np.isclose(lca.score, 3.125)
fastlca_brightway.disable()  # bw2calc's own solvers again
```

`fastlca_brightway.monte_carlo(lca, iterations)` solves the draws of `next(lca)` in batches and
returns their characterized scores. `lca` needs `use_distributions=True`, `lci()` and `lcia()`.
It always starts with a new draw, and the settings of `enable` don't apply to it.

## Monte Carlo

Each draw of a Monte Carlo needs a new solve, and that is most of its time with Brightway's own solvers.
[The comparison](examples/README.md) has the numbers, and a script to repeat it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="examples/monte_carlo-dark.svg">
  <img alt="Milliseconds per Monte Carlo draw with each solver" src="examples/monte_carlo.svg">
</picture>

Data: Life Cycle Inventory database of the Swiss Federal Administration, BAFU:2026, obtained from
openLCA Nexus (<https://nexus.openlca.org/>), provided by GreenDelta.

## Options of `enable`

| option | default | what it sets |
|---|---|---|
| `precision` | `"f64"` | `"mixed"`: factors in single precision, solves refined in double |
| `threads` | `1` | threads of the factorizations and solves; `-1` for every core |
| `single_demand` | `"auto"` | `"auto"`: GMRES the first time a matrix is seen, then its factors; `"lu"`: always factorize |
| `monte_carlo_solver` | `"refactor"` | `"gmres"`: GMRES solves each draw of `next(lca)` with the factors of the first, to `gmres_tolerance` (`1e-15`); `single_demand` and `precision` don't apply to these solves |
| `check`, `check_tolerance`, `check_finite` | as in `fastlca` | the checks of the solves and of their input |

## What it replaces, and its limits

- It replaces the direct solves and the factorizations of `LCA`, `MultiLCA` and
  `FastScoresOnlyMultiLCA`, for the whole process.
- These are private members of bw2calc. `enable()` raises an error if one is missing.
- `FastScoresOnlyMultiLCA` still asks for PARDISO, UMFPACK or KLU. Without them, pass
  `calculation_config=CalculationConfig(direct_solver="superlu")`; fastlca then solves.
