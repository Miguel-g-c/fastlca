"""Is a change slower, and does it change an answer? Two builds of the program, in turns."""

import math
import os
import statistics
import subprocess
import time
from pathlib import Path

import click

from . import datasets, runner

SOLVERS = ("fastlca-f64", "fastlca-mixed")
# name, key in the output of the program, judged. One solve is too short to judge: it moves by
# more than the limit between two runs of the same build
PHASES = (
    ("analysis", "analyze", True),
    ("factorization", "factor", True),
    ("refactorization", "refactor", True),
    ("32 transposed solves", "intensities", True),
    ("one solve", "solve", False),
    ("one transposed solve", "tsolve", False),
)
# below it, two builds of the same code differ too, by where the linker puts the code
LIMIT = 1.02
# of the backward error, row by row: the default tolerance of fastLCA's check
LARGEST_ERROR = 1e-10
ANSWERS = ("lu_nnz", "solve_hash", "tsolve_hash", "intensities_hash")

SLOWER = 3  # the exit code


def compare(
    builds: tuple[Path, Path],
    matrices: list[tuple[runner.Matrix, int]],
    threads: int,
    rounds: int,
    max_load: float,
) -> int:
    """Prints a table for each matrix, given with its repetitions, and returns the exit code."""
    cases = [(matrix, solver, reps) for matrix, reps in matrices for solver in SOLVERS]
    runs: dict[tuple, tuple[list, list]] = {(m.name, s): ([], []) for m, s, _ in cases}
    for turn in range(rounds):
        wait_until_quiet(max_load)
        click.echo(f"round {turn + 1} of {rounds}", err=True)
        for matrix, solver, reps in cases:
            # the build that goes first alternates
            for side in (0, 1) if turn % 2 == 0 else (1, 0):
                result = measure(builds[side], matrix, solver, threads, reps)
                runs[matrix.name, solver][side].append(result)

    click.echo(f"{threads} thread(s), {rounds} round(s). Ratios are HEAD / BASE: above 1, slower")
    slower = differ = 0
    for (name, solver), (base, head) in runs.items():
        click.echo(f"\n{name}, {solver}")
        for phase, key, judged in PHASES:
            best = ratio(*(min(r[f"{key}_min_s"] for r in side) for side in (head, base)))
            pairs = [ratio(h[f"{key}_s"], b[f"{key}_s"]) for b, h in zip(base, head, strict=True)]
            median = statistics.median(pairs)
            over = judged and median > LIMIT and best > LIMIT
            slower += over
            mark = "SLOWER" if over else "" if judged else "(not judged)"
            click.echo(f"  {phase:22} median {median:6.3f}  best {best:6.3f}  {mark}".rstrip())
        same = len({tuple(r[key] for key in ANSWERS) for r in base + head}) == 1
        differ += not same
        click.echo(f"  answers: {'same bits' if same else 'differ'}")

    click.echo(f"\n{differ} of {len(runs)} answers differ, {slower} phases are slower")
    return 1 if differ else SLOWER if slower else 0


def ratio(head: float, base: float) -> float:
    """Not a number when the phase is too short for the clock: then it is never slower."""
    return head / base if base else math.nan


def measure(program: Path, matrix: runner.Matrix, solver: str, threads: int, reps: int) -> dict:
    settings = runner.Settings(repetitions=reps)
    what = f"{matrix.name}, {solver}, {datasets.shown(program)}"
    try:
        result = runner.execute(program, matrix.path, runner.SOLVE, solver, threads, settings)
    except subprocess.TimeoutExpired as error:
        raise click.ClickException(f"{what}: not done after {error.timeout} s") from error
    except click.ClickException as error:
        raise click.ClickException(f"{what}: {error.message}") from error
    errors = [result["solve_resid"], result["tsolve_resid"]]
    # a solve that failed has no number here
    if not all(error is not None and error <= LARGEST_ERROR for error in errors):
        raise click.ClickException(f"{what}: a backward error is above {LARGEST_ERROR}")
    return result


def wait_until_quiet(max_load: float) -> None:
    if not hasattr(os, "getloadavg"):  # Windows
        return
    if os.getloadavg()[0] >= max_load:
        click.echo(f"waiting for a load of the machine below {max_load}", err=True)
    while os.getloadavg()[0] >= max_load:
        time.sleep(10)
