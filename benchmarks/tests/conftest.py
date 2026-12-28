import os
import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest

from fastlca_benchmarks import datasets, runner

PIPELINE = """
from fastlca_benchmarks.datasets import Dataset, RawFile
from fastlca_benchmarks.matrix import Matrices, sum_exchanges

DATASET = Dataset("Invented", "https://example.org", "none", "Credit to nobody", "open", 2, {files})

def build(raw):
{body}
"""


@pytest.fixture
def add_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Path]:
    """Adds a dataset `invented/<version>` to a data folder of its own."""
    monkeypatch.setattr(datasets, "DATA", tmp_path / "data")

    def add(version: str, body: str, files: str = "()") -> Path:
        folder = tmp_path / "data" / "invented" / version
        (folder / "raw").mkdir(parents=True)
        lines = "\n".join(f"    {line}" for line in body.strip().splitlines())
        (folder / "pipeline.py").write_text(PIPELINE.format(files=files, body=lines))
        return folder

    return add


@pytest.fixture
def program() -> Path:
    """The benchmark program. On a machine without it the test is skipped, but not in the
    continuous integration."""
    if not runner.PROGRAM.exists() and not os.environ.get("CI"):
        pytest.skip("the benchmark program is not built")
    return runner.PROGRAM


@pytest.fixture
def write_zip(tmp_path: Path) -> Callable[[dict[str, str]], Path]:
    """Writes an archive with these files, by name."""

    def write(files: dict[str, str]) -> Path:
        path = tmp_path / "database.zip"
        with zipfile.ZipFile(path, "w") as z:
            for name, text in files.items():
                z.writestr(name, text)
        return path

    return write
