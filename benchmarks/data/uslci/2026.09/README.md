# USLCI 2026.09

The life cycle inventory database of the United States, by the National Renewable Energy
Laboratory, version v1.2026-09.0. This is the database alone. Its electricity comes from another
repository, so here every input of electricity is cut off. The
[LCA Commons](../../lca-commons/2026.11/README.md) has both.

| | |
|---|---|
| source | <https://www.lcacommons.gov>, repository `USLCI_Database_Public`, 32 MB, and EPA's TRACI 3.0 for openLCA, `TRACI_3.0_json_v1.3.0_noflows.zip`, 38 MB |
| license | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) for the database: no conditions. 31 of its processes carry a copyright notice of their own: read them before you use the data for something else than a benchmark |
| credit | U.S. Life Cycle Inventory Database v1.2026-09.0, National Renewable Energy Laboratory, Federal LCA Commons, <https://www.lcacommons.gov> |

```bash
uv run bench data fetch uslci/2026.09
uv run bench data build uslci/2026.09
```

The server refuses programs, so `fetch` prints the address of the database. Open it in a browser,
and put the file in the folder that `fetch` names.

## The matrices

The rules follow openLCA's:

- **Columns.** A column is a process and the product it makes, or the waste it treats. A process
  with several products gets a column for each, and its other exchanges are split with the factors
  of its default allocation method. A causal factor that is missing counts as 1. Without factors
  the process gets one column, for its reference product, and its other products are left out.
- **Units.** Amounts are converted to the reference unit of the flow.
- **Signs.** What a process makes or treats is positive, what it takes from others is negative.
  Waste that it hands over is an input from the treatment, so negative too. An avoided product
  counts the other way.
- **Links.** An input goes to its default provider. The exchanges without one are cut
  off, as the Federal LCA Commons intends.
- **B** has the elementary flows, resources negative and emissions positive.
- **C** has the 13 impact categories of TRACI 3.0. Of two factors for one flow the
  first counts, and factors for a single region are left out, as in a calculation without regions.

## What was verified

Only what every dataset has to satisfy. The source publishes no results to compare with, and the
matrices were not compared with those of openLCA.
