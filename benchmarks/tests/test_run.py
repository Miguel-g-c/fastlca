import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from click.testing import CliRunner

from fastlca_benchmarks import datasets, runner
from fastlca_benchmarks.cli import main
from fastlca_benchmarks.matrix import read_csc


def bench(*arguments: object, exit_code: int | None = 0) -> str:
    """What the command prints. `exit_code` None: any, for real times, which vary."""
    result = CliRunner().invoke(main, [str(a) for a in arguments])
    assert exit_code is None or result.exit_code == exit_code, result.output
    return result.output


RESULT = {
    f"{phase}_{kind}": 1.0
    for phase in ("analyze", "factor", "refactor", "solve", "tsolve", "intensities")
    for kind in ("s", "min_s")
} | {
    "error": None,
    "lu_nnz": 3,
    "solve_hash": "a",
    "tsolve_hash": "b",
    "intensities_hash": "c",
    "solve_resid": 1e-16,
    "tsolve_resid": 1e-16,
}


@pytest.fixture
def fake_program(tmp_path: Path):
    """A program that has one solver and does what `lines` say when it measures."""

    def write(lines: str, name: str = "program") -> Path:
        path = tmp_path / name
        about = '{"fastlca": "0", "suitesparse": "0", "blas": "none", "simd": "none"}'
        path.write_text(
            f"#!/bin/sh\ncase $1 in\nsolvers) echo fastlca-f64;;\nabout) echo '{about}';;\n"
            f"*) {lines};;\nesac\n"
        )
        path.chmod(0o755)
        return path

    return write


@pytest.fixture
def built(add_dataset) -> str:
    add_dataset("1", "return Matrices(sum_exchanges([1.0, 1.0], [0, 1], [0, 1], (2, 2)))")
    bench("data", "build", "invented/1")
    return "invented/1"


@pytest.mark.parametrize(
    ("lines", "options", "status", "reason"),
    [
        ("echo 'a secret path' >&2; exit 7", [], "error", "exit code 7"),
        ("sleep 5", ["--timeout", 1], "timeout", "not done after 1 s"),
        ('echo \'{"error": null, "solve_resid": null}\'', [], "error", "a solve failed"),
        ('echo \'{"error": "singular"}\'', [], "error", "singular"),
    ],
)
def test_what_goes_wrong_is_recorded(fake_program, built, tmp_path, lines, options, status, reason):
    program, output = fake_program(lines), tmp_path / "result.jsonl"
    code = 1 if status == "error" else 0
    bench("run", built, "--binary", program, "--output", output, *options, exit_code=code)
    line = json.loads(output.read_text().splitlines()[1])
    assert (line["status"], line["reason"]) == (status, reason)
    assert "secret" not in output.read_text()
    assert f"| `fastlca-f64` | {status}: {reason} |" in bench("report", output)


def test_a_dense_solver_is_left_out_when_the_memory_is_small(built, monkeypatch):
    monkeypatch.setattr(runner, "memory", lambda: 100)
    matrix = runner.Matrix(built, datasets.pipelines((built,))[0].matrix, None)
    line = runner.measure(Path("not used"), matrix, "solve", "lapack", 1, runner.Settings())
    assert line["status"] == "left out"


def test_report_divides_by_fastlca_at_the_same_threads(tmp_path):
    header = {
        "date": "2026-01-01",
        "machine": {"processor": "P", "cores": 2, "memory_gb": 8, "system": "S"},
        "program": {"fastlca": "1", "source": "commit c", "suitesparse": "7", "blas": "b"},
        "settings": {"repetitions": 5},
        "credits": {"m": "Credit to nobody"},
    }
    common = {"matrix": "m", "workload": "inverse", "n": 1000, "nonzeros": 9, "status": "ok"}
    lines = [
        common | {"solver": solver, "threads": threads, "inverse_s": time, "peak_rss_mb": 10.0}
        for solver, threads, time in [
            ("fastlca-f64", 1, 2.0),
            ("klu", 1, 3.0),
            ("fastlca-f64", 4, 0.5),
            ("klu", 4, 2.0),
        ]
    ]
    for line, columns in zip(lines, (1000, 512, 1000, 1000), strict=True):
        line["inverse_cols"] = columns
    path = tmp_path / "result.jsonl"
    path.write_text("\n".join(json.dumps(line) for line in [header, *lines]))
    text = bench("report", path)
    assert "| `klu` | 3.00 s (1.50) | 10 MB |" in text
    assert "| `klu` | 2.00 s (4.00) | 10 MB |" in text
    assert text.count("`klu`: extrapolated from 512 columns.") == 1
    assert "- m: Credit to nobody" in text


@pytest.mark.parametrize(
    ("change", "exit_code", "said"),
    [
        ({}, 0, "0 of 2 answers differ, 0 phases are slower"),
        ({"tsolve_hash": "other"}, 1, "answers: differ"),
        ({"lu_nnz": 4}, 1, "answers: differ"),
        ({"factor_s": 1.1, "factor_min_s": 1.1}, 3, "SLOWER"),
        ({"factor_s": 1.1}, 0, "0 phases are slower"),  # the best time is as good
        ({"solve_s": 2.0, "solve_min_s": 2.0}, 0, "0 phases are slower"),  # not judged
        ({"solve_resid": 1e-9}, 1, "a backward error is above"),
        ({"solve_resid": None}, 1, "a backward error is above"),
        ({"error": "singular"}, 1, "singular"),
    ],
)
def test_compare(fake_program, built, change, exit_code, said):
    base = fake_program(f"echo '{json.dumps(RESULT)}'", "base")
    head = fake_program(f"echo '{json.dumps(RESULT | change)}'", "head")
    options = ["--rounds", 2, "--max-load", 1e9]
    assert said in bench("compare", base, head, built, *options, exit_code=exit_code)


def test_compare_a_phase_too_short_for_the_clock(fake_program, built):
    zero = RESULT | {"refactor_s": 0.0, "refactor_min_s": 0.0}
    base, head = (fake_program(f"echo '{json.dumps(zero)}'", name) for name in ("base", "head"))
    text = bench("compare", base, head, built, "--rounds", 2, "--max-load", 1e9)
    assert "refactorization        median    nan  best    nan" in text


def test_compare_refuses_what_is_not_an_even_comparison(fake_program, built):
    base, head = (fake_program("exit 1", name) for name in ("base", "head"))
    options = [built, "--max-load", 1e9]
    assert "the same file" in bench("compare", base, base, *options, exit_code=2)
    assert "has to be even" in bench("compare", base, head, *options, "--rounds", 3, exit_code=2)


def test_a_report_says_which_program_it_measured(fake_program, built, tmp_path, monkeypatch):
    program, output = (
        fake_program(f"echo '{json.dumps(RESULT | {'peak_rss_mb': 1.0})}'"),
        tmp_path / "r",
    )
    bench("run", built, "--binary", program, "--output", output)
    assert "(given with --binary)" in bench("report", output)

    # without --binary the program is built first, and is that of the commit
    monkeypatch.setattr(runner, "PROGRAM", program)
    monkeypatch.setattr(runner, "build_program", lambda: program)
    bench("run", built, "--output", output)
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    assert f"(commit {commit}" in bench("report", output)


# amounts of a size that no time, count or error has, and so are the results made of them
SECRET = """
a = sum_exchanges([7.310391e12, -2.918273e12, 8.127364e12], [0, 0, 1], [0, 1, 1], (2, 2))
b = sum_exchanges([4.519283e21, 6.271839e21], [0, 0], [0, 1], (1, 2))
c = sum_exchanges([3.847261e12], [0], [0], (1, 1)).tocsr()
return Matrices(a, b, c)
"""


def test_no_command_shows_or_writes_a_value(add_dataset, program, tmp_path):
    folder, result = add_dataset("secret", SECRET), tmp_path / "result.jsonl"
    name, copy = "invented/secret", tmp_path / "copy"
    shutil.copy(program, copy)
    workloads = [part for w in runner.WORKLOADS for part in ("--workload", w)]
    said = [
        bench("data", "fetch", name),
        bench("data", "build", name),
        bench("data", "list"),
        bench("run", name, "--quick", *workloads, "--binary", program, "--output", result),
        bench("report", result),
        bench("compare", program, copy, name, "--rounds", 2, "--max-load", 1e9, exit_code=None),
        result.read_text(),
        (folder / "output" / "dataset.json").read_text(),
    ]
    a = read_csc(folder / "output" / "technosphere.csc").toarray()
    b = sp.load_npz(folder / "output" / "biosphere.npz").toarray()
    c = sp.load_npz(folder / "output" / "characterization.npz").toarray()
    inverse = np.linalg.inv(a)
    values = np.abs(
        np.concatenate([m.ravel() for m in (a, b, c, inverse, b @ inverse, c @ b @ inverse)])
    )
    values = values[values > 0]
    assert "same bits" in said[5]
    for text in said:
        numbers = re.findall(r"\d[\d,]*\.?\d*(?:e[+-]?\d+)?", text)
        found = np.array([float(number.replace(",", "")) for number in numbers])
        assert not np.isclose(found[:, None], values, rtol=1e-3, atol=0).any()
