"""USLCI v1.2026-09.0, the life cycle inventory database of the United States, alone."""

from pathlib import Path

from fastlca_benchmarks.datasets import OPEN, Dataset, RawFile
from fastlca_benchmarks.formats import openlca_json
from fastlca_benchmarks.matrix import Matrices

DATABASE = "National_Renewable_Energy_Laboratory-USLCI_Database_Public.zip"
METHOD = "TRACI_3.0_json_v1.3.0_noflows.zip"
SERVER = "https://www.lcacommons.gov/lca-collaboration"
REPOSITORY = "National_Renewable_Energy_Laboratory@USLCI_Database_Public"
COMMIT = "fddfc1a7a6c93e1a71f457446df7813245c828e6"

DATASET = Dataset(
    title="USLCI 2026.09, National Renewable Energy Laboratory (v1.2026-09.0)",
    page=f"{SERVER}/National_Renewable_Energy_Laboratory/USLCI_Database_Public",
    license="CC0 1.0, and 31 processes carry a copyright notice of their own",
    credit=(
        "U.S. Life Cycle Inventory Database v1.2026-09.0, National Renewable Energy Laboratory, "
        "Federal LCA Commons, https://www.lcacommons.gov"
    ),
    access=OPEN,
    repetitions=41,
    files=(
        RawFile(
            DATABASE,
            "d1b354d11b757efecd8f456077744e83b9c74b4df0d99e18256bdd0335ac5009",
            f"{SERVER}/ws/public/download/json/repository_{REPOSITORY}@{COMMIT}",
        ),
        RawFile(
            METHOD,
            "e0fcc8b6da26b8f3b7c06b7b0596e1a52570dd404e6cf5aaeef2c7b341856fc6",
            f"https://dmap-data-commons-ord.s3.amazonaws.com/lciafmt/traci/{METHOD}",
        ),
    ),
)


def build(raw: Path) -> Matrices:
    return openlca_json.build(raw / DATABASE, methods=raw / METHOD)
