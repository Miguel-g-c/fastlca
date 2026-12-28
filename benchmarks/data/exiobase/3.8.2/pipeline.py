"""EXIOBASE 3.8.2, product by product, 2022."""

from pathlib import Path

from fastlca_benchmarks.datasets import OPEN, Dataset, RawFile
from fastlca_benchmarks.formats import exiobase
from fastlca_benchmarks.matrix import Matrices, identity_minus

ARCHIVE = "IOT_2022_pxp.zip"

DATASET = Dataset(
    title="EXIOBASE 3.8.2, product by product, 2022",
    page="https://zenodo.org/records/5589597",
    license="CC BY-SA 4.0",
    credit="EXIOBASE 3.8.2, EXIOBASE consortium, https://doi.org/10.5281/zenodo.5589597, CC BY-SA 4.0",
    access=OPEN,
    repetitions=5,
    files=(RawFile(ARCHIVE, "9cac03b3fe7e52ba2a5a25aa77e3af09b4085957f611b90de911da9dc4668ff2"),),
    group="exiobase",
    verifies="A",
)


def download(raw: Path) -> None:
    exiobase.download(raw, doi="10.5281/zenodo.5589597")


def build(raw: Path) -> Matrices:
    # this version ships the coefficients, and they are used as they are
    coefficients, sectors = exiobase.read_square_table(raw / ARCHIVE, "A.txt")
    return Matrices(identity_minus(coefficients), products=sectors)


def verify(raw: Path, matrices: Matrices) -> str:
    return exiobase.verify(raw / ARCHIVE, matrices)
