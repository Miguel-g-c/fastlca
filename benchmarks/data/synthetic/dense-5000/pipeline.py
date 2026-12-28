"""A synthetic matrix with 1% of its entries, spread evenly."""

from pathlib import Path

from fastlca_benchmarks.datasets import OPEN, Dataset
from fastlca_benchmarks.matrix import Matrices
from fastlca_benchmarks.runner import generate

DATASET = Dataset(
    title="Synthetic matrix with 1% of its entries, 5,000 columns",
    page="none: the benchmark program makes it",
    license="none needed: it holds no data of a database",
    credit="Synthetic matrix of fastLCA",
    access=OPEN,
    repetitions=25,
)


def build(raw: Path) -> Matrices:
    return Matrices(generate("dense", n=5000, seed=3, density=0.01))
