"""examples/monte_carlo.py on a small invented database: it compares the same draws, it stops when
the ways disagree, and it doesn't show the database."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import bw2calc as bc
import numpy as np
import pytest
import scipy.sparse as sp

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "monte_carlo.py"
_spec = importlib.util.spec_from_file_location("monte_carlo_example", SCRIPT)
assert _spec is not None and _spec.loader is not None
example = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(example)

# Digits that no time or version is likely to have. The second input of process 0 comes in two
# exchanges, one input is negative, and one lognormal exchange has the amount 0.
EXCHANGES = [
    # row, column, amount, sigma
    (0, 0, 1.0, 0.0),
    (1, 1, 1.0, 0.0),
    (2, 2, 1.0, 0.0),
    (1, 0, -0.273941, 0.2),
    (2, 0, -0.158327, 0.3),
    (2, 0, -0.316259, 0.1),
    (0, 1, -0.194753, 0.4),
    (0, 2, 0.047861, 0.5),
    (1, 2, 0.0, 0.5),
]
FLOWS_OF_PROCESSES = [[1.739251, 0.0, 0.628417], [0.0, 2.385169, 0.0]]
FACTORS = [[1.482937, 27.361849]]


@pytest.fixture
def database(tmp_path):
    row, col, amount, sigma = (np.array(values) for values in zip(*EXCHANGES, strict=True))
    np.savez(tmp_path / "exchanges.npz", row=row, col=col, amount=amount, sigma=sigma)
    sp.save_npz(tmp_path / "biosphere.npz", sp.csc_matrix(FLOWS_OF_PROCESSES))
    sp.save_npz(tmp_path / "characterization.npz", sp.csr_matrix(FACTORS))
    return tmp_path


def first_draws(database):
    config = bc.CalculationConfig(use_distributions=True, seed=1)
    lca = bc.LCA({0: 1}, data_objs=[example.datapackage(database)], calculation_config=config)
    lca.lci()
    draws = [lca.technosphere_matrix.toarray()]
    next(lca)
    return np.array([*draws, lca.technosphere_matrix.toarray()])


def test_the_package_built_twice_gives_the_same_draws(database):
    draws = first_draws(database)
    assert np.array_equal(draws, first_draws(database))
    assert not np.array_equal(draws[0], draws[1])  # they are draws, not the amounts


def test_the_draws_keep_the_signs_and_the_certain_amounts(database):
    for draw in first_draws(database):
        assert np.array_equal(np.diag(draw), [1, 1, 1])
        assert draw[1, 0] < 0 and draw[2, 0] < 0 and draw[0, 1] < 0
        assert draw[0, 2] > 0
        assert draw[1, 2] == 0


def test_a_run_ends_with_a_table_that_shows_nothing_of_the_database(database):
    command = [sys.executable, SCRIPT, database, "--draws", "3"]
    run = subprocess.run(command, capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    assert "superlu" in run.stdout.lower() and "enable()" in run.stdout
    output = run.stdout + run.stderr
    assert str(database) not in output
    secret = [abs(e[2]) for e in EXCHANGES] + [*np.ravel(FLOWS_OF_PROCESSES), *np.ravel(FACTORS)]
    digits = {f"{value:.6f}"[:6] for value in secret if value not in (0.0, 1.0)}
    assert not [number for number in digits if number in output]


def results():
    return {
        "superlu": example.Result(1.0, [2.0, 4.0], ("first", "last")),
        "enable": example.Result(1.0, [2.0, 4.0], ("first", "last")),
        "sampling": example.Result(1.0, [], ("first", "last")),
    }


def test_the_script_stops_when_a_way_had_other_draws():
    ways = results()
    ways["sampling"] = example.Result(1.0, [], ("first", "other"))
    with pytest.raises(SystemExit, match="sampling"):
        example.largest_differences(ways, "enable")


def test_the_script_stops_when_a_way_has_other_scores():
    ways = results()
    ways["superlu"] = example.Result(1.0, [2.0, 4.0 * (1 + 1e-5)], ("first", "last"))
    with pytest.raises(SystemExit, match="superlu"):
        example.largest_differences(ways, "enable")
