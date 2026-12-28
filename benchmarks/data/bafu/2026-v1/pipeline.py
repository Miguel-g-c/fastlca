"""BAFU:2026 v1, the life cycle inventory database of the Swiss Federal Administration."""

from pathlib import Path

from fastlca_benchmarks.datasets import TERMS, Dataset, RawFile
from fastlca_benchmarks.formats import ecospold1
from fastlca_benchmarks.matrix import Matrices

INVENTORIES = "BAFU-2026 v1_ecoSpold v1.zip"
RESULTS = "BAFU-2026 v1_LCIA Results_corrected.zip"

DATASET = Dataset(
    title="BAFU:2026 v1, Swiss Federal Administration",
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
        RawFile(INVENTORIES, "ebaab56717a6227b5eb271fcb4c86fb9db206115eb937fb0ec0b10d7accf26c7"),
        RawFile(
            RESULTS,
            "a692f72705baac82fc59e85e00389302446ac2d5e921ab9df86fce7441a49e01",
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
    return ecospold1.verify(raw / RESULTS, matrices, expected=(57.7, 88.5, 97.9, 99.0))
