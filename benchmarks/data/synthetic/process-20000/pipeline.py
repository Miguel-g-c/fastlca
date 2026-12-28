"""A synthetic process database with 20,000 processes."""

from pathlib import Path

from fastlca_benchmarks.datasets import OPEN, Dataset
from fastlca_benchmarks.matrix import Matrices
from fastlca_benchmarks.runner import generate

DATASET = Dataset(
    title="Synthetic process database, 20,000 processes",
    page="none: the benchmark program makes it",
    license="none needed: it holds no data of a database",
    credit="Synthetic matrix of fastLCA",
    access=OPEN,
    repetitions=25,
)


def build(raw: Path) -> Matrices:
    return Matrices(generate("eco", n=20000, seed=2))
