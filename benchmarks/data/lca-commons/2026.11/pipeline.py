"""The Federal LCA Commons, its repositories merged into one database, 2026-11-06."""

from pathlib import Path

from fastlca_benchmarks.datasets import OPEN, Dataset, RawFile
from fastlca_benchmarks.formats import openlca_json
from fastlca_benchmarks.matrix import Matrices

DATABASE = "Federal_LCA_Commons-commons_merged.zip"
SERVER = "https://www.lcacommons.gov/lca-collaboration"
COMMIT = "c9c8cafcbb7a0e145ffb5913e3c572769290ee9a"

DATASET = Dataset(
    title="Federal LCA Commons 2026.11, merged",
    page=f"{SERVER}/Federal_LCA_Commons/commons_merged",
    license="CC0 1.0, and 31 processes carry a copyright notice of their own",
    credit="Federal LCA Commons, merged repository of 2026-11-06, https://www.lcacommons.gov",
    access=OPEN,
    repetitions=41,
    files=(
        RawFile(
            DATABASE,
            "1ded185617d4de67f8ed6933c473a68d65c232dd738779179e8559a31dfd056d",
            f"{SERVER}/ws/public/download/json/"
            f"repository_Federal_LCA_Commons@commons_merged@{COMMIT}",
        ),
    ),
)


def build(raw: Path) -> Matrices:
    # the archive holds its own methods
    return openlca_json.build(raw / DATABASE, methods=raw / DATABASE)
