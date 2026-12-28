"""USEEIO 2.6.0, the environmentally extended input-output model of the United States."""

from pathlib import Path

import click
import numpy as np
import polars as pl
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fastlca_benchmarks.datasets import OPEN, Dataset, RawFile
from fastlca_benchmarks.matrix import Matrices, identity_minus

WORKBOOK = "USEEIOv2.6.0-phoebe-23.xlsx"

DATASET = Dataset(
    title="USEEIO 2.6.0, US EPA (phoebe-23)",
    page="https://doi.org/10.5281/zenodo.17457336",
    license="CC BY 4.0",
    credit="USEEIO v2.6.0-phoebe-23, US EPA, https://doi.org/10.5281/zenodo.17457336, CC BY 4.0",
    access=OPEN,
    repetitions=41,
    files=(
        RawFile(
            WORKBOOK,
            "865cf7e6840f878f1ef55e2fb3265d02a41313449378da31e8a21b3a26c02893",
            f"https://zenodo.org/api/records/17457336/files/{WORKBOOK}/content",
        ),
    ),
    group="workbooks",
    verifies="A",
)


def read_sheet(raw: Path, name: str) -> pl.DataFrame:
    """A sheet whose first column, renamed `row`, holds the names of the rows."""
    sheet = pl.read_excel(raw / WORKBOOK, sheet_name=name)
    return sheet.rename({sheet.columns[0]: "row"})


def amounts(sheet: pl.DataFrame, columns: list[str]) -> np.ndarray:
    return sheet.select(pl.col(columns).cast(pl.Float64)).to_numpy()


def build(raw: Path) -> Matrices:
    requirements = read_sheet(raw, "A")  # row: the commodity bought; column: the one that buys
    commodities = requirements["row"].to_list()
    b = read_sheet(raw, "B")
    flows = b["row"].to_list()
    c = read_sheet(raw, "C")
    # columns are chosen by name, so every table has the order of the rows of A and of B
    return Matrices(
        technosphere=identity_minus(amounts(requirements, commodities)),
        biosphere=sp.csc_matrix(amounts(b, commodities)),
        characterization=sp.csr_matrix(amounts(c, flows)),
        products=commodities,
        flows=flows,
    )


def verify(raw: Path, matrices: Matrices) -> str:
    sheet = read_sheet(raw, "L")
    if sheet["row"].to_list() != matrices.products:
        raise click.ClickException("the rows of L are not those of A")
    published = amounts(sheet, matrices.products)
    inverse = spla.splu(matrices.technosphere).solve(np.eye(len(matrices.products)))
    largest = np.abs(inverse - published).max() / np.abs(published).max()
    if not largest < 1e-12:
        raise click.ClickException(f"the inverse of A is not L: relative difference {largest:.1e}")
    return f"the inverse of A is the L of the workbook, largest relative difference {largest:.1e}"
