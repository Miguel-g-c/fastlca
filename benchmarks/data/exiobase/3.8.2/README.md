# EXIOBASE 3.8.2

A multi-regional input-output table of the world: 200 products in 49 regions, so 9,800 sectors.
This is the table from product to product of the year 2022.

| | |
|---|---|
| source | <https://zenodo.org/records/5589597>, `IOT_2022_pxp.zip`, 717 MB |
| license | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/): anyone may use it and pass it on, with credit and under the same license |
| credit | EXIOBASE 3.8.2, EXIOBASE consortium, <https://doi.org/10.5281/zenodo.5589597>, CC BY-SA 4.0 |

```bash
uv run bench data fetch exiobase/3.8.2
uv run bench data build exiobase/3.8.2
```

pymrio downloads the file from Zenodo.

## The matrix

A = I - Z, where Z is the table `A.txt` of the archive: the euros of each product that a sector
buys for one euro of its output. A column is the sector that buys. Nothing is cut off and no value
is changed.

A third of its entries are nonzero. There is no B or C.

## What was verified

Solving A x = y for the final demand of the archive (`Y.txt`, all its columns added) gives its
gross output (`x.txt`): the total differs by a relative 1.1e-13, no sector is more than 1e-6 off,
and the 1,653 sectors without output solve to 0. Every build repeats this.
