# Federal LCA Commons 2026.11

The repositories of the US Federal LCA Commons merged into one database, of 2026-11-06: USLCI, the
US electricity baseline, forest products and others. The Commons says that the merged database has
"not undergone additional review".

| | |
|---|---|
| source | <https://www.lcacommons.gov>, repository `commons_merged`, 51 MB |
| license | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) for the database: no conditions. 31 of its processes carry a copyright notice of their own: read them before you use the data for something else than a benchmark |
| credit | Federal LCA Commons, merged repository of 2026-11-06, <https://www.lcacommons.gov> |

```bash
uv run bench data fetch lca-commons/2026.11
uv run bench data build lca-commons/2026.11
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
- **Links.** An input goes to its default provider. The exchanges without one, as the
  Commons intends, and the few whose provider does not provide the flow are cut off.
- **B** has the elementary flows, resources negative and emissions positive.
- **C** has the 30 impact categories of the methods in the archive. Of two factors for one flow the
  first counts, and factors for a single region are left out, as in a calculation without regions.

## What was verified

Only what every dataset has to satisfy. The source publishes no results to compare with, and the
matrices were not compared with those of openLCA.
