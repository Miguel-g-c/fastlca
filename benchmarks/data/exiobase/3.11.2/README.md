# EXIOBASE 3.11.2

A multi-regional input-output table of the world: 200 products in 49 regions, so 9,800 sectors.
This is the table from product to product of the year 2022.

| | |
|---|---|
| source | <https://zenodo.org/records/23039074>, `IOT_2022_pxp.zip`, 269 MB |
| license | [EXIOBASE license](https://zenodo.org/records/23039074/files/LICENSE.txt), based on CC BY-NC-SA 4.0 |
| credit | EXIOBASE 3.11.2, EXIOBASE consortium, <https://doi.org/10.5281/zenodo.23039074> |

**Read the license first.** From version 3.9 on, only universities, non-profit research
institutes, environmental or social NGOs and public bodies may use EXIOBASE for free, and not
commercially. Anyone else needs a license from the consortium, or can take
[version 3.8.2](../3.8.2/README.md), which is open to everybody. Results may be published with
credit, but no coefficient of the database, no multiplier derived from it, nor any raw data point.

```bash
uv run bench data fetch exiobase/3.11.2
uv run bench data build exiobase/3.11.2
```

pymrio downloads the file from Zenodo.

## The matrix

A = I - Z, where Z holds the euros of each product that a sector buys for one euro of its output.
A column is the sector that buys. This version has no table of coefficients, so the pipeline makes
it: the flows between sectors (`Z.txt`) times the reciprocal of the gross output (`x.txt`) of the
sector that buys, and 0 for a sector without output. Nothing is cut off.

A third of its entries are nonzero. There is no B or C.

## What was verified

Solving A x = y for the final demand of the archive (`Y.txt`, all its columns added) gives its
gross output: the total differs by a relative 7.6e-14, no sector is more than 1e-6 off, and the
2,154 sectors without output solve to 0. Every build repeats this.
