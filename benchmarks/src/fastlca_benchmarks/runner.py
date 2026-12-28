"""Runs the benchmark program (benchmarks/solvers), one process for each measurement, and writes
a result file: JSON Lines, first the machine and the method, then a line for each measurement.

A result file holds times, memory, counts and relative errors. It has no value of a matrix, no
hash of a solution, and nothing that names the machine or its user.
"""

import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import click
import scipy.sparse as sp

from .datasets import BENCHMARKS
from .matrix import read_csc, read_size

PROGRAM = (
    BENCHMARKS.parent
    / "target"
    / "release"
    / ("fastlca-benchmark.exe" if sys.platform == "win32" else "fastlca-benchmark")
)


def build_program() -> Path:
    """Builds the program from the files of this repository. Nothing to do when it is fresh."""
    root = BENCHMARKS.parent
    # the folder is named, for it can be another one in the settings of the user
    command = ["cargo", "build", "--release", "-p", "fastlca-benchmark", "--target-dir", "target"]
    try:
        subprocess.run(command, check=True, cwd=root)
    except FileNotFoundError as error:
        raise click.ClickException("cargo is missing: install Rust, https://rustup.rs") from error
    except subprocess.CalledProcessError as error:
        raise click.ClickException("the benchmark program does not build, see above") from error
    return PROGRAM


def generate(profile: str, n: int, seed: int, density: float = 0.0) -> sp.csc_matrix:
    """A synthetic matrix from the generators that the tests of the solver use."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "matrix.csc"
        options = {"profile": profile, "n": n, "seed": seed, "density": density, "out": path}
        arguments = [str(a) for name, value in options.items() for a in (f"--{name}", value)]
        subprocess.run([build_program(), "gen", *arguments], check=True, stdout=subprocess.DEVNULL)
        return read_csc(path)


# every variable that a BLAS takes its number of threads from
BLAS_THREADS = (
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
)

# what is kept of the output of the program, by workload: what the report shows
PHASES = ("analyze", "factor", "refactor", "solve", "tsolve", "intensities")
KEPT = {
    "solve": (
        *(f"{phase}_min_s" for phase in PHASES),
        "lu_nnz",
        "solve_resid",
        "tsolve_resid",
        "peak_rss_mb",
    ),
    "inverse": ("inverse_s", "inverse_cols", "peak_rss_mb"),
    "monte-carlo": ("mc_iter_s", "mc_throughput_per_s", "mc_worst_resid"),
    "upstream": (
        "intensities_all_q_s",
        "tree_from_intensities_s",
        "tree_per_node_solves_s",
        "rel_diff",
    ),
    "sensitivity": (
        "gradient_all_s",
        "all_by_finite_differences_est_s",
        "fd_check_worst_rel_err",
    ),
}
WORKLOADS = tuple(KEPT)
SOLVE = WORKLOADS[0]


@dataclass(frozen=True)
class Matrix:
    """A matrix to measure: a dataset, or a file of the user."""

    name: str
    path: Path
    credit: str | None


@dataclass(frozen=True)
class Settings:
    repetitions: int = 5
    inverse_columns: int = 512
    draws: int = 100
    timeout: int = 1800  # seconds, for each process


def solvers(program: Path) -> list[str]:
    """The solvers that this build of the program has."""
    return _output([program, "solvers"]).split()


def _output(command: list) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def _arguments(workload: str, solver: str, threads: int, settings: Settings) -> tuple[list, int]:
    """The arguments of the program, and the threads of the BLAS. Every solver gets the same
    number of threads. Where the work splits into independent parts (blocks of columns of the
    inverse, draws), they run side by side on one thread each."""
    t = ["--threads", threads]
    if workload == SOLVE:
        return ["run", "--skip-inverse", "--reps", settings.repetitions, *t], threads
    if workload == "upstream":
        return ["upstream", "--nodes", 2000, *t], threads
    if workload == "sensitivity":
        return ["sensitivity", "--checks", 3, *t], threads
    if workload == "monte-carlo":
        draws = ["--mc", settings.draws, "--mc-sigma", 0.1, "--mc-threads", threads]
        return ["run", "--skip-inverse", "--reps", 1, *draws], 1
    inverse = ["run", "--reps", 1, "--inv-cols", settings.inverse_columns]
    if solver.removesuffix("-refined") in ("lapack", "pardiso"):
        # these two run the threads inside the BLAS or their own library
        return [*inverse, *t], threads
    return [*inverse, "--inv-threads", threads], 1


def execute(
    program: Path, matrix: Path, workload: str, solver: str, threads: int, settings: Settings
) -> dict:
    """Runs one process and returns what it printed. An exception says what went wrong."""
    (command, *arguments), blas = _arguments(workload, solver, threads, settings)
    env = os.environ | dict.fromkeys(BLAS_THREADS, str(blas))
    line = [program, command, "--matrix", matrix, "--solver", solver, *arguments]
    done = subprocess.run(
        [str(a) for a in line],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=settings.timeout,
    )
    if done.returncode:
        click.echo(done.stderr.strip(), err=True)
        raise click.ClickException(f"exit code {done.returncode}")
    try:
        result = json.loads(done.stdout.splitlines()[-1])
    except (IndexError, ValueError) as error:
        raise click.ClickException("no result, or one that is not a number") from error
    if result.get("error"):
        raise click.ClickException(result["error"])
    return result


def measure(
    program: Path, matrix: Matrix, workload: str, solver: str, threads: int, settings: Settings
) -> dict:
    """One measurement, as a line of the result file."""
    n, nonzeros = read_size(matrix.path)
    line = {"matrix": matrix.name, "workload": workload, "solver": solver, "threads": threads}
    line |= {"n": n, "nonzeros": nonzeros}
    copies = threads if workload == "monte-carlo" else 1
    total = memory()
    if solver.startswith("lapack") and total and 16 * n * n * copies > total / 2:
        return line | {"status": "left out", "reason": "a dense matrix needs too much memory"}
    try:
        result = execute(program, matrix.path, workload, solver, threads, settings)
    except subprocess.TimeoutExpired:
        return line | {"status": "timeout", "reason": f"not done after {settings.timeout} s"}
    except click.ClickException as error:
        return line | {"status": "error", "reason": error.message}
    kept = {key: result[key] for key in KEPT[workload] if key in result}
    if any(v is None or (isinstance(v, float) and not math.isfinite(v)) for v in kept.values()):
        return line | {"status": "error", "reason": "a solve failed"}
    return line | {"status": "ok"} | kept


def run(
    binary: Path | None,
    matrices: list[Matrix],
    workloads: tuple[str, ...],
    names: tuple[str, ...],
    threads: tuple[int, ...],
    settings: Settings,
    output: Path,
) -> Iterator[dict]:
    """Measures every combination and writes each line to `output` when it is done. Without
    `binary`, the program is that of this checkout: `build_program` made it."""
    program = binary or PROGRAM
    source = "given with --binary" if binary else f"commit {_commit()}"
    header = {
        "date": datetime.now().astimezone().isoformat(timespec="minutes"),
        "machine": machine(),
        "program": json.loads(_output([program, "about"])) | {"source": source},
        "settings": asdict(settings),
        "credits": {m.name: m.credit for m in matrices},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        f.write(json.dumps(header) + "\n")
        for matrix in matrices:
            for workload in workloads:
                for count in threads:
                    for solver in names:
                        line = measure(program, matrix, workload, solver, count, settings)
                        f.write(json.dumps(line) + "\n")
                        f.flush()
                        yield line


def machine() -> dict:
    total = memory()
    return {
        "processor": _processor(),
        "cores": os.cpu_count(),
        "memory_gb": round(total / 2**30) if total else None,
        "system": f"{platform.system()} {platform.release()} {platform.machine()}",
    }


def memory() -> int | None:
    """The memory of the machine in bytes; None on Windows, which has no `sysconf`."""
    if not hasattr(os, "sysconf"):
        return None
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def _processor() -> str:
    if sys.platform == "darwin":
        return _output(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
    info = Path("/proc/cpuinfo")
    lines = info.read_text().splitlines() if info.exists() else []
    names = (line.split(":")[1].strip() for line in lines if line.startswith("model name"))
    return next(names, platform.processor() or platform.machine())


def _commit() -> str:
    """The commit of the repository, with `-dirty` when files have changed since."""
    git = ["git", "-C", str(BENCHMARKS), "describe", "--always", "--dirty", "--exclude=*"]
    try:
        return _output(git).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
