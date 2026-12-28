"""BAFU:2026 v2, the life cycle inventory database of the Swiss Federal Administration."""

from pathlib import Path

from fastlca_benchmarks.datasets import TERMS, Dataset, RawFile
from fastlca_benchmarks.formats import ecospold1
from fastlca_benchmarks.matrix import Matrices

INVENTORIES = "BAFU-2026 v2_ecoSpold v1.zip"
RESULTS = "BAFU-2026 v2_LCIA Results.zip"

DATASET = Dataset(
    title="BAFU:2026 v2, Swiss Federal Administration",
    page="https://nexus.openlca.org/database/BAFU",
    license=(
        "BAFU's terms of use of 23.06.2026: free to use, not to sell or to pass on, as it is or "
        "in another database. The license agreement of openLCA Nexus (GreenDelta) applies too"
    ),
    credit=(
        "Life Cycle Inventory database of the Swiss Federal Administration, BAFU:2026, obtained "
        "from openLCA Nexus (https://nexus.openlca.org/), provided by GreenDelta"
    ),
    access=TERMS,
    repetitions=41,
    files=(
        RawFile(INVENTORIES, "9df39e605662bea7c4237778b7de211fcb48f08c97d95891bc127b17ca3e4368"),
        RawFile(
            RESULTS,
            "304b1b4aaa9a639602d57a5aaa6db8c566b0595bf69a2ff42aeee237c85591db",
            optional=True,
        ),
    ),
    group="workbooks",
    verifies="A and B",
)


def build(raw: Path) -> Matrices:
    return ecospold1.build(raw / INVENTORIES)


def verify(raw: Path, matrices: Matrices) -> str | None:
    # the products, in percent, within 0.1, 1, 5 and 20% of the published result
    return ecospold1.verify(raw / RESULTS, matrices, expected=(57.3, 88.7, 97.9, 99.0))
