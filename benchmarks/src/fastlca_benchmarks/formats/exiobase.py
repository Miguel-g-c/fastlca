"""EXIOBASE 3: the tables of one year, as tab-separated text in a zip."""

import itertools
import zipfile
from pathlib import Path

import click
import numpy as np
import polars as pl
import scipy.linalg

from ..matrix import Matrices

Labels = list[tuple[str, ...]]


def download(raw: Path, doi: str) -> None:
    """The product by product tables of 2022, from Zenodo."""
    import pymrio

    try:
        pymrio.download_exiobase3(raw, years=[2022], system="pxp", doi=doi)
    finally:
        # it has the names of the user and of the machine
        (raw / "download_log.json").unlink(missing_ok=True)


def read_table(archive: Path, name: str, header_rows: int) -> tuple[np.ndarray, Labels, Labels]:
    """The amounts of a table, the labels of its rows and those of its columns. The first two
    columns are the region and the sector of the row."""
    with zipfile.ZipFile(archive) as z:
        member = next((m for m in z.namelist() if m.split("/")[-1] == name), None)
        if member is None:
            raise click.ClickException(f"{archive.name} has no {name}")
        with z.open(member) as f:
            header = [
                line.decode().rstrip("\r\n").split("\t")[2:]
                for line in itertools.islice(f, header_rows)
            ]
        labels = ["column_1", "column_2"]
        amounts = [f"column_{i + 3}" for i in range(len(header[0]))]
        table = pl.read_csv(
            z.read(member),
            separator="\t",
            has_header=False,
            # a header of two rows has a third with the names of the label columns
            skip_rows=header_rows + (header_rows > 1),
            schema=dict.fromkeys(labels, pl.String) | dict.fromkeys(amounts, pl.Float64),
        )
    columns = list(zip(*header, strict=True))
    return table.select(amounts).to_numpy(), table.select(labels).rows(), columns


def read_square_table(archive: Path, name: str) -> tuple[np.ndarray, Labels]:
    """A table from sectors to sectors, and the sectors."""
    amounts, rows, columns = read_table(archive, name, header_rows=2)
    if rows != columns:
        raise click.ClickException(f"the rows of {name} are not its columns")
    return amounts, rows


def read_output(archive: Path, sectors: Labels) -> np.ndarray:
    """The gross output x of each sector."""
    x, rows, _ = read_table(archive, "x.txt", header_rows=1)
    if rows != sectors:
        raise click.ClickException("x.txt has other sectors than the matrix")
    return x[:, 0]


def verify(archive: Path, matrices: Matrices) -> str:
    """Solves A x = y for the final demand y of the source and compares x with its gross
    output."""
    y, rows, _ = read_table(archive, "Y.txt", header_rows=2)
    if rows != matrices.products:
        raise click.ClickException("Y.txt has other sectors than the matrix")
    published = read_output(archive, matrices.products)
    x = scipy.linalg.solve(matrices.technosphere.toarray(), y.sum(axis=1), overwrite_a=True)
    total = abs(x.sum() - published.sum()) / abs(published.sum())
    active = published != 0
    apart = np.abs(x - published)[active] > 1e-6 * np.abs(published[active])
    not_zero = np.count_nonzero(x[~active])
    if not total < 1e-6 or apart.any() or not_zero:
        raise click.ClickException(
            "the final demand does not give the gross output of the source: relative difference "
            f"of the total {total:.1e}, {np.count_nonzero(apart)} sectors with output are more than "
            f"1e-6 off, {not_zero} sectors without output solve to another value"
        )
    return (
        f"the final demand gives the gross output, relative difference of the total {total:.1e}; "
        f"none of the {apart.size:,} sectors with output is more than 1e-6 off, and the "
        f"{np.count_nonzero(~active):,} without output solve to 0"
    )
