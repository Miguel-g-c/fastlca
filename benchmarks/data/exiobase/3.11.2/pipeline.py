"""EXIOBASE 3.11.2, product by product, 2022."""

from pathlib import Path

import numpy as np

from fastlca_benchmarks.datasets import RESTRICTED, Dataset, RawFile
from fastlca_benchmarks.formats import exiobase
from fastlca_benchmarks.matrix import Matrices, identity_minus

ARCHIVE = "IOT_2022_pxp.zip"

DATASET = Dataset(
    title="EXIOBASE 3.11.2, product by product, 2022",
    page="https://zenodo.org/records/23039074",
    license=(
        "EXIOBASE license, based on CC BY-NC-SA 4.0. Only universities, non-profit research "
        "institutes, environmental or social NGOs and public bodies may use it for free, and "
        "not commercially. "
        "Anyone else needs a license: https://zenodo.org/records/23039074/files/LICENSE.txt"
    ),
    credit="EXIOBASE 3.11.2, EXIOBASE consortium, https://doi.org/10.5281/zenodo.23039074",
    access=RESTRICTED,
    repetitions=5,
    files=(RawFile(ARCHIVE, "b3cf7c284e9db17fc99e67419fe32698b52cccc60ba9a04e6eb130eda68e66ce"),),
    group="exiobase",
    verifies="A",
)


def download(raw: Path) -> None:
    exiobase.download(raw, doi="10.5281/zenodo.23039074")


def build(raw: Path) -> Matrices:
    # this version has no A.txt: the coefficients are the flows Z between sectors, divided by
    # the gross output x of the sector that buys
    flows, sectors = exiobase.read_square_table(raw / ARCHIVE, "Z.txt")
    x = exiobase.read_output(raw / ARCHIVE, sectors)
    # the reciprocal first: Z / x has other last bits
    reciprocal = np.divide(1.0, x, out=np.zeros_like(x), where=x != 0)
    return Matrices(identity_minus(flows * reciprocal), products=sectors)


def verify(raw: Path, matrices: Matrices) -> str:
    return exiobase.verify(raw / ARCHIVE, matrices)
