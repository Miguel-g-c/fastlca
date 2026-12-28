# USEEIO 2.6.0

The environmentally extended input-output model of the United States, by the US Environmental
Protection Agency. It has 408 commodities. It is small and nearly dense, and the easiest database
to start with.

| | |
|---|---|
| source | <https://doi.org/10.5281/zenodo.17457336>, `USEEIOv2.6.0-phoebe-23.xlsx`, 9 MB |
| license | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): anyone may use it and pass it on, with credit |
| credit | USEEIO v2.6.0-phoebe-23, US EPA, <https://doi.org/10.5281/zenodo.17457336>, CC BY 4.0 |

```bash
uv run bench data fetch useeio/2.6.0
uv run bench data build useeio/2.6.0
```

## The matrices

All of them are sheets of the workbook, with their values as they are:

- A = I - `A`: the dollars of each commodity needed for one dollar of the commodity of the column,
  domestic and imported.
- B is `B`: 17 greenhouse gases by commodity, in kg per dollar.
- C is `C`: one indicator, the sum of the gases in kg CO2-eq.

Nothing is allocated here, and nothing is cut off.

## What was verified

The inverse of A is the sheet `L` of the workbook, the model's own inverse. The largest difference
is 3.0e-15 of the largest entry. Every build repeats this.
B and C are not compared with anything.
