import json
import xml.etree.ElementTree as ET

import pytest
from click.testing import CliRunner

from fastlca_benchmarks.cli import main


def bench(*arguments: object, exit_code: int = 0) -> str:
    result = CliRunner().invoke(main, [str(a) for a in arguments])
    assert result.exit_code == exit_code, result.output
    return result.output


@pytest.fixture
def results(tmp_path):
    """Writes a result file with (solver, seconds to the first result, backward error)."""

    def write(*measured, name="a", machine="P"):
        header = {
            "machine": {"processor": machine},
            "program": {"fastlca": "1"},
            "settings": {},
            "credits": {},
        }
        lines = [
            {
                "matrix": "mine",
                "workload": "solve",
                "threads": 1,
                "status": "ok",
                "solver": solver,
                "analyze_min_s": 0.0,
                "factor_min_s": seconds * 0.9,
                "solve_min_s": seconds * 0.1,
                "solve_resid": 1e-16,
                "tsolve_resid": error,
            }
            for solver, seconds, error in measured
        ]
        path = tmp_path / f"{name}.jsonl"
        path.write_text("\n".join(json.dumps(line) for line in [header, *lines]))
        return path

    return write


def test_the_fastest_settings_are_as_accurate_as_fastlca(results):
    said = bench(
        "chart",
        results(
            ("fastlca-f64", 1.0, 1e-15),
            ("umfpack", 4.0, 1e-16),
            ("umfpack-symmetric-irstep1", 3.0, 1e-15),
            ("umfpack-symmetric-irstep0", 2.0, 1e-11),
            ("klu", 5.0, 1e-9),
        ),
        "--phase",
        "first",
    )
    assert "| mine | default | 1.00 s | 4.00 s | 5.00 s \\* |" in said
    assert "| | fastest | 1.00 s | 3.00 s | none |" in said
    assert "`umfpack-symmetric-irstep1`" in said and "irstep0" not in said


def test_a_solver_that_failed_is_not_compared(results):
    path = results(("fastlca-f64", 1.0, 1e-15), ("klu", 5.0, 1e-15))
    text = path.read_text().splitlines()
    text[2] = json.dumps(json.loads(text[2]) | {"status": "timeout"})
    path.write_text("\n".join(text))
    assert "KLU" not in bench("chart", path)


def test_files_of_two_machines_are_not_compared(results):
    one = results(("fastlca-f64", 1.0, 1e-15))
    other = results(("klu", 1.0, 1e-15), name="b", machine="Q")
    assert "more than one machine" in bench("chart", one, other, exit_code=1)


def test_the_graph_has_a_file_for_light_and_for_dark_pages(results, tmp_path):
    path = results(("fastlca-f64", 1.0, 1e-15), ("faer", 200.0, 1e-9))
    bench("chart", path, "--output", tmp_path / "graph.svg")
    for name in ("graph.svg", "graph-dark.svg"):
        texts = [e.text for e in ET.parse(tmp_path / name).iter() if e.tag.endswith("text")]
        # the bar of faer is cut at the end of the axis, and its label has the number
        assert "200×*" in texts and "1.0×" in texts
