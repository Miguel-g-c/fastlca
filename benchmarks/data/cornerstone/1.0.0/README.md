# Cornerstone EEIO 1.0.0

An environmentally extended input-output model of the United States, by the Cornerstone
Sustainability Data Initiative. It has 406 commodities and is nearly dense.

| | |
|---|---|
| source | the tables that [bedrock](https://github.com/cornerstone-data/bedrock) v1.0.0, the program behind the model, keeps in a public bucket: five files, 2 MB. It is the snapshot `01366126`, which the [release](https://github.com/cornerstone-data/bedrock/releases/tag/v1.0.0) names |
| license | [Cornerstone Data Pipeline Attribution License 1.0](https://github.com/cornerstone-data/bedrock/blob/main/LICENSE.txt): anyone may use the data that bedrock makes, and has to give credit and the link to the license when showing it |
| credit | Created from [bedrock code](https://github.com/cornerstone-data/bedrock) v1.0.0 by the Cornerstone Sustainability Data Initiative, <http://doi.org/10.5281/zenodo.25500382> |

The files carry no license of their own. The one above is that of the program, which has a clause
on the data it makes. The bucket can be read by anyone but is not an official release, so don't
pass the files on.

```bash
uv run bench data fetch cornerstone/1.0.0
uv run bench data build cornerstone/1.0.0
```

## The matrices

- A = I - (`Adom_USA` + `Aimp_USA`): the dollars of each commodity, domestic and imported, needed
  for one dollar of the commodity of the column.
- B is `B_USA`: 7 greenhouse gases by commodity, in kg CO2-eq per dollar.
- C is a row of ones: B is in CO2-eq already, so the indicator is the sum of the gases.

Nothing is allocated here, and nothing is cut off. No value is changed.

## What was verified

(I - `Adom_USA`) q = y for the final demand `y_nab_USA` gives the output `scaled_q_USA`, both of the
same snapshot: the largest relative difference of a sector is 3.5e-15. Every build repeats this.
`Aimp_USA` and B are not compared with anything.
