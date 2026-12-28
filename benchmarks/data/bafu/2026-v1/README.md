# BAFU:2026 v1

The life cycle inventory database of the Swiss Federal Administration, by the Federal Office for
the Environment (BAFU). It is in the shape of the databases that LCA programs use
every day. There is a [newer version](../2026-v2/README.md).

| | |
|---|---|
| source | <https://nexus.openlca.org/database/BAFU>, after logging in and accepting the terms: `BAFU-2026 v1_ecoSpold v1.zip`, 38 MB, and `BAFU-2026 v1_LCIA Results_corrected.zip`, 9 MB |
| license | BAFU's terms of use of 23.06.2026: free to use and process, for example in LCA studies and calculators. Nobody may sell the data or pass it on, as it is or in another database. The end user license agreement of openLCA Nexus, by GreenDelta, applies too, and is stricter: read both before you download |
| credit | Life Cycle Inventory database of the Swiss Federal Administration, BAFU:2026, obtained from openLCA Nexus (<https://nexus.openlca.org/>), provided by GreenDelta |

```bash
uv run bench data fetch bafu/2026-v1      # says where to put the files you downloaded
uv run bench data build bafu/2026-v1
```

The results are optional. Without them the matrix is built and marked as not verified.

## The matrices

Each EcoSpold dataset is one process with one product, already allocated.

- A has a column for each process and a row for its product. The output is positive and an input
  negative, in the units of the database.
- No exchange is cut off: every input has a process that makes it.
- `exchanges.npz` has the exchanges behind A one by one, with the uncertainty of the lognormal ones,
  nearly all of them. The database gives the square of the geometric standard deviation, so sigma is
  half its logarithm. It is 0 for the exchanges without uncertainty, and for the few with a normal
  distribution.
- B has the elementary flows, positive in both directions, as in the database.
- C is no method of BAFU. It has one indicator with nine names of greenhouse gases and their
  factors for 100 years from the sixth report of the IPCC. It exists to check the matrix.

## What was verified

The greenhouse gases of every product, C B A^-1, against the GWP100 that BAFU publishes, with all
its gases. Of 11,680 products with a result, 57.7 / 88.5 / 97.9 / 99.0% are within 0.1 / 1 / 5 / 20%. C lacks
the other gases, so they cannot all agree. Left out are 110 products whose name differs in the workbook and
157 with a published result near 0. The build fails if a share gets more than 0.1 points lower.
