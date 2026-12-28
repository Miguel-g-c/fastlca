"""Cornerstone EEIO 1.0.0, an environmentally extended input-output model of the United States."""

from pathlib import Path

import click
import numpy as np
import polars as pl
import scipy.sparse as sp

from fastlca_benchmarks.datasets import OPEN, Dataset, RawFile
from fastlca_benchmarks.matrix import Matrices, identity_minus

# the snapshot that the release names: https://github.com/cornerstone-data/bedrock/releases/tag/v1.0.0
SNAPSHOT = (
    "https://storage.googleapis.com/cornerstone-default/snapshots/"
    "01366126258e096a1712263c961ce49bbbf4d958"
)
DOMESTIC, IMPORTED, EMISSIONS = "Adom_USA.parquet", "Aimp_USA.parquet", "B_USA.parquet"
DEMAND, OUTPUT = "y_nab_USA.parquet", "scaled_q_USA.parquet"

DATASET = Dataset(
    title="Cornerstone EEIO 1.0.0, Cornerstone Sustainability Data Initiative",
    page="https://github.com/cornerstone-data/bedrock",
    license=(
        "Cornerstone Data Pipeline Attribution License 1.0, "
        "https://github.com/cornerstone-data/bedrock/blob/main/LICENSE.txt"
    ),
    credit=(
        "Created from [bedrock code](https://github.com/cornerstone-data/bedrock) v1.0.0 by the "
        "Cornerstone Sustainability Data Initiative, http://doi.org/10.5281/zenodo.25500382. License: "
        "https://github.com/cornerstone-data/bedrock/blob/main/LICENSE.txt"
    ),
    access=OPEN,
    repetitions=41,
    files=tuple(
        RawFile(name, sha256, f"{SNAPSHOT}/{name}")
        for name, sha256 in (
            (DOMESTIC, "6628317e58c13bc1b42be228f65ee3eda8f0d8bd2903c37e7f6b109e3d75466d"),
            (IMPORTED, "33f88aefee8eb2fb4ec22140f70a7a46d33fc95a700ae60bfd207730fdcfd44a"),
            (EMISSIONS, "fcfe743bd8c0ae027aeb2fc91210a961e04bdf4d6d98b635e263a2bace897fcc"),
            (DEMAND, "e3c7f85f1e97acbd97f8b2929767da868e1aed466522946c2d7b9fa94f77dd09"),
            (OUTPUT, "5f3d75d292b7f1424c62108be0c0100b4d828829f152bf874ac08b3d4474f000"),
        )
    ),
    verifies="the domestic part of A",
)


def read_table(path: Path) -> tuple[np.ndarray, list[str], list[str]]:
    """The amounts, the names of the rows and those of the columns."""
    table = pl.read_parquet(path)
    # the names of the rows are the only column of text
    (names,) = [c for c in table.columns if table[c].dtype == pl.String]
    amounts = table.drop(names)
    return amounts.cast(pl.Float64).to_numpy(), table[names].to_list(), amounts.columns


def build(raw: Path) -> Matrices:
    domestic, sectors, buyers = read_table(raw / DOMESTIC)
    imported, *imported_names = read_table(raw / IMPORTED)
    emissions, gases, emitters = read_table(raw / EMISSIONS)
    if not sectors == buyers == emitters or imported_names != [sectors, sectors]:
        raise click.ClickException("the tables have other sectors, or another order of them")
    return Matrices(
        technosphere=identity_minus(domestic + imported),
        biosphere=sp.csc_matrix(emissions),
        # B is in kg CO2-eq already, so the only indicator is the sum of the gases
        characterization=sp.csr_matrix(np.ones((1, len(gases)))),
        products=sectors,
        flows=gases,
    )


def verify(raw: Path, matrices: Matrices) -> str:
    """The final demand for domestic products gives the output of each sector, both published
    with the matrices: (I - Adom) q = y."""
    domestic, sectors, _ = read_table(raw / DOMESTIC)
    demand, demand_sectors, _ = read_table(raw / DEMAND)
    output, output_sectors, _ = read_table(raw / OUTPUT)
    if not sectors == demand_sectors == output_sectors:
        raise click.ClickException("the demand or the output has other sectors")
    published = output[:, 0]
    q = np.linalg.solve(np.eye(len(sectors)) - domestic, demand[:, 0])
    # a sector without output has rounding noise, small beside the largest output
    size = np.where(published != 0, np.abs(published), np.abs(published).max())
    largest = (np.abs(q - published) / size).max()
    if not largest < 1e-12:
        raise click.ClickException(
            f"the domestic demand does not give the output: relative difference {largest:.1e}"
        )
    return (
        "the final demand for domestic products gives the output of every sector, largest "
        f"relative difference {largest:.1e}"
    )
