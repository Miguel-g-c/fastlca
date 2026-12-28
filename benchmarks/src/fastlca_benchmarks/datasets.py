"""The datasets: a folder `data/<database>/<version>/` for each, with a `pipeline.py` that
says where its files come from and how they become matrices.

A pipeline has:

* `DATASET`, a [`Dataset`];
* `build(raw)`, which reads the files of the folder `raw` and returns `Matrices`;
* `verify(raw, matrices)`, if the source publishes something to compare with. It returns
  what it compared, in words, or None when the optional file for it is missing. It raises
  an error when the comparison fails. `DATASET.verifies` says which matrices it covers;
* `download(raw)`, if the files don't come from plain addresses.
"""

import hashlib
import importlib.util
import json
import os
import shutil
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import click
import numpy as np
import scipy.sparse as sp

from .matrix import Matrices, check, write_csc

BENCHMARKS = Path(__file__).parents[2]
DATA = BENCHMARKS / "data"

OPEN = "open"
TERMS = "after accepting terms"
RESTRICTED = "restricted"


@dataclass(frozen=True)
class RawFile:
    name: str
    sha256: str
    url: str | None = None
    optional: bool = False


@dataclass(frozen=True)
class Dataset:
    title: str  # the name and the version, which a graph shows, then a comma and the rest
    page: str  # where a person finds the files
    license: str
    credit: str  # the line the license asks for, printed under every report
    access: str  # OPEN, TERMS or RESTRICTED (who may use it is limited)
    repetitions: int  # of each phase in `bench compare`: enough for a stable best time
    files: tuple[RawFile, ...] = ()
    group: str | None = None  # the dependency group it needs
    verifies: str | None = None  # the matrices that `verify` covers, such as "A"


@dataclass(frozen=True)
class Pipeline:
    id: str
    folder: Path
    module: ModuleType

    @property
    def dataset(self) -> Dataset:
        return self.module.DATASET

    @property
    def raw(self) -> Path:
        return self.folder / "raw"

    @property
    def matrix(self) -> Path:
        return self.folder / "output" / "technosphere.csc"

    @property
    def summary(self) -> dict | None:
        """`dataset.json`, which `build` writes last; None: not built."""
        path = self.folder / "output" / "dataset.json"
        return json.loads(path.read_text()) if path.exists() else None

    def missing(self) -> list[RawFile]:
        return [f for f in self.dataset.files if not (self.raw / f.name).exists()]

    def state(self) -> str:
        if self.summary:
            return "built"
        return "to download" if any(not f.optional for f in self.missing()) else "ready to build"


def pipelines(ids: tuple[str, ...] = ()) -> list[Pipeline]:
    """The datasets with these ids, or all of them."""
    known = {p.parent.relative_to(DATA).as_posix(): p for p in DATA.glob("*/*/pipeline.py")}
    if unknown := [i for i in ids if i not in known]:
        raise click.ClickException(
            f"no dataset {', '.join(unknown)}. There are: {', '.join(sorted(known))}"
        )
    return [_load(i, known[i]) for i in ids or sorted(known)]


def _load(dataset_id: str, path: Path) -> Pipeline:
    spec = importlib.util.spec_from_file_location(f"pipeline {dataset_id}", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return Pipeline(dataset_id, path.parent, module)


def shown(path: Path) -> str:
    """A path as a message has it: from the current folder, so without the name of the user."""
    try:
        return os.path.relpath(path)
    except ValueError:  # Windows, on another drive
        return str(path)


def fetch(pipeline: Pipeline) -> list[RawFile]:
    """Downloads the files that are missing and checks them. Returns those that a person has
    to download."""
    missing = pipeline.missing()
    if not missing:
        return []
    pipeline.raw.mkdir(exist_ok=True)
    if hasattr(pipeline.module, "download"):
        _require_group(pipeline)
        pipeline.module.download(pipeline.raw)
    by_hand = [f for f in pipeline.missing() if f.url is None or not _download(f, pipeline.raw)]
    for file in missing:
        if file not in by_hand:
            _check_sha256(pipeline.raw / file.name, file)
    return by_hand


def _download(file: RawFile, folder: Path) -> bool:
    """False when the server refuses: some answer only to a browser."""
    assert file.url
    click.echo(f"downloading {file.name}")
    part = folder / f"{file.name}.part"
    try:
        with urllib.request.urlopen(file.url, timeout=60) as answer, part.open("wb") as f:
            shutil.copyfileobj(answer, f)
    except urllib.error.HTTPError as error:
        click.echo(f"the server answered {error.code}")
        return False
    except OSError as error:
        raise click.ClickException(f"the download of {file.name} failed: {error}") from error
    part.rename(folder / file.name)
    return True


def _check_sha256(path: Path, file: RawFile) -> None:
    with path.open("rb") as f:
        found = hashlib.file_digest(f, "sha256").hexdigest()
    if found != file.sha256:
        raise click.ClickException(
            f"{shown(path)} is not the file this pipeline was written for: its SHA-256 is\n{found}, "
            f"not\n{file.sha256}. Remove it and get this version of the database."
        )


def _require_group(pipeline: Pipeline) -> None:
    group = pipeline.dataset.group
    package = {"exiobase": "pymrio", "workbooks": "fastexcel"}.get(group or "")
    if package and importlib.util.find_spec(package) is None:
        raise click.ClickException(
            f"{pipeline.id} needs another package. Install it with: uv sync --all-groups"
        )


def build(pipeline: Pipeline) -> tuple[Matrices, str]:
    """Builds the matrices, checks them and writes them to `output/`. Also returns what was
    verified, in words."""
    if pipeline.state() == "to download":
        raise click.ClickException(
            f"files of {pipeline.id} are missing. Get them with: uv run bench data fetch {pipeline.id}"
        )
    _require_group(pipeline)
    files = [f for f in pipeline.dataset.files if (pipeline.raw / f.name).exists()]
    for file in files:
        _check_sha256(pipeline.raw / file.name, file)
    matrices = pipeline.module.build(pipeline.raw)
    check(matrices)
    verified = None
    if hasattr(pipeline.module, "verify"):
        verified = pipeline.module.verify(pipeline.raw, matrices)
        why = "the file with the published results is not here"
    else:
        why = "the pipeline compares it with nothing"
    _write(pipeline, matrices, files, pipeline.dataset.verifies if verified else None)
    what = pipeline.dataset.verifies
    return matrices, f"verified, {what}: {verified}" if verified else f"not verified: {why}"


def _write(
    pipeline: Pipeline, matrices: Matrices, files: list[RawFile], verified: str | None
) -> None:
    output = pipeline.matrix.parent
    # a build that stops halfway leaves no dataset.json, so the dataset does not count as built
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir()
    write_csc(matrices.technosphere, pipeline.matrix)
    if matrices.biosphere is not None:
        sp.save_npz(output / "biosphere.npz", matrices.biosphere)
    if matrices.characterization is not None:
        sp.save_npz(output / "characterization.npz", matrices.characterization)
    if matrices.exchanges is not None:
        np.savez_compressed(output / "exchanges.npz", **vars(matrices.exchanges))
    summary = {
        "id": pipeline.id,
        "n": matrices.technosphere.shape[0],
        "nonzeros": int(matrices.technosphere.nnz),
        "sha256": {f.name: f.sha256 for f in files},
        "license": pipeline.dataset.license,
        "credit": pipeline.dataset.credit,
        "verified": verified,  # the matrices compared with published results
    }
    (output / "dataset.json").write_text(json.dumps(summary, indent=2) + "\n")
