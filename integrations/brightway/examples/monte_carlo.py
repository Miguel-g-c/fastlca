"""Times Monte Carlo in Brightway with each of its solvers and with fastlca. README.md says how to
run it. Each way runs in a process of its own, on one thread, with the same draws."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import NamedTuple

import bw2calc as bc
import bw_processing as bwp
import numpy as np
import scipy.sparse as sp
from bw2calc.utils import DIRECT_SOLVERS
from fastlca_benchmarks import bars

import fastlca_brightway

LIBRARIES = ("OPENBLAS_NUM", "OMP_NUM", "VECLIB_MAXIMUM", "MKL_NUM")
ONE_THREAD = {f"{library}_THREADS": "1" for library in LIBRARIES}
WARM_UP, SEED = 3, 1
LARGEST_DIFFERENCE = 1e-6

LABELS = {
    "pardiso": "PARDISO",
    "umfpack": "UMFPACK",
    "klu": "KLU",
    "superlu": "SuperLU",  # what "auto" picks after `pip install bw2calc` alone
    "enable": "fastlca, enable()",
    "monte_carlo": "fastlca, monte_carlo()",
    "sampling": "sampling alone",
}


class Result(NamedTuple):
    seconds: float  # per draw
    scores: list[float]
    draws: tuple[str, str]  # checksums of the first and the last technosphere matrix


def datapackage(folder: Path) -> bwp.Datapackage:
    """The database as Brightway takes it. Every part has a fixed name: the random numbers of a
    part depend on its name, and one without a name gets another in each process."""
    exchanges = np.load(folder / "exchanges.npz")
    biosphere = sp.load_npz(folder / "biosphere.npz").tocoo()
    factors = sp.load_npz(folder / "characterization.npz").tocoo()
    amount, sigma = exchanges["amount"], exchanges["sigma"]
    lognormal = (sigma > 0) & (amount != 0)

    uncertainty = np.zeros(amount.size, dtype=bwp.UNCERTAINTY_DTYPE)
    uncertainty["uncertainty_type"] = np.where(lognormal, 2, 0)  # the numbers of stats_arrays
    uncertainty["loc"] = np.log(np.abs(amount), where=lognormal, out=amount.copy())
    uncertainty["scale"] = np.where(lognormal, sigma, np.nan)
    uncertainty["shape"] = uncertainty["minimum"] = uncertainty["maximum"] = np.nan
    uncertainty["negative"] = amount < 0

    package = bwp.create_datapackage(name="database")
    first_flow = biosphere.shape[1]  # the ids of the flows come after those of the processes
    for name, row, column, values, more in [
        ("technosphere_matrix", exchanges["row"], exchanges["col"], amount, uncertainty),
        ("biosphere_matrix", biosphere.row + first_flow, biosphere.col, biosphere.data, None),
        ("characterization_matrix", factors.col + first_flow, factors.row, factors.data, None),
    ]:
        ids = np.zeros(values.size, dtype=bwp.INDICES_DTYPE)
        ids["row"], ids["col"] = row, column
        package.add_persistent_vector(
            matrix=name, name=name, indices_array=ids, data_array=values, distributions_array=more
        )
    return package


def checksum(lca: bc.LCA) -> str:
    matrix = lca.technosphere_matrix.tocsr()  # the same order of the values in every way
    return hashlib.sha256(matrix.data.tobytes()).hexdigest()


def run(way: str, folder: Path, draws: int) -> Result:
    """Times one way, in this process."""
    solver = way if way in DIRECT_SOLVERS else "auto"
    config = {"use_distributions": True, "seed": SEED, "direct_solver": solver}
    lca = bc.LCA({0: 1}, data_objs=[datapackage(folder)], calculation_config=config)
    if way == "enable":
        fastlca_brightway.enable()
    if way == "sampling":  # without lci(), next() draws the matrices and solves nothing
        lca.load_lci_data()
        lca.load_lcia_data()
    else:
        lca.lci()
        lca.lcia()
    first_draw = checksum(lca)

    def calculate(count: int) -> list[float]:
        if way == "monte_carlo":
            return fastlca_brightway.monte_carlo(lca, count).tolist()
        scores = []
        for _ in range(count):
            next(lca)
            scores.append(0.0 if way == "sampling" else float(lca.score))
        return scores

    calculate(WARM_UP)
    start = time.perf_counter()
    scores = calculate(draws)
    return Result((time.perf_counter() - start) / draws, scores, (first_draw, checksum(lca)))


def run_in_own_process(way: str, folder: Path, draws: int) -> Result:
    command = [sys.executable, __file__, folder, "--draws", str(draws), "--way", way]
    # UMFPACK warns of an almost singular matrix at each draw. Here the scores are compared.
    environment = os.environ | ONE_THREAD | {"PYTHONWARNINGS": "ignore"}
    output = subprocess.check_output(command, env=environment)
    seconds, scores, checksums = json.loads(output)
    return Result(seconds, scores, tuple(checksums))


def largest_differences(results: dict[str, Result], reference_way: str) -> dict[str, float]:
    """The largest relative difference of each way's scores from the reference's. Stops the script
    if the draws or the scores aren't the same."""
    reference = results[reference_way]
    differences = {}
    for way, result in results.items():
        if result.draws != reference.draws:
            sys.exit(f"{way}: its draws are not those of the other ways")
        if way == "sampling":
            continue
        differences[way] = np.max(np.abs(np.divide(result.scores, reference.scores) - 1))
        if not differences[way] <= LARGEST_DIFFERENCE:
            sys.exit(f"{way}: its scores differ by {differences[way]:.0e}")
    return differences


def draw_graph(results: dict[str, Result], machine: str, file: Path) -> None:
    sampling = results["sampling"].seconds * 1000
    rows = []
    for way in sorted(results, key=lambda way: -results[way].seconds):
        if way == "sampling":
            continue
        color = "fastlca" if way in ("enable", "monte_carlo") else "other"
        total = results[way].seconds * 1000
        parts = (
            bars.Segment(sampling, f"{color}_soft"),
            bars.Segment(total - sampling, color),
        )
        rows.append(bars.Row(LABELS[way], (bars.Bar(parts, f"{total:.1f} ms"),)))
    bars.write(
        bars.Figure(
            title="Monte Carlo in Brightway",
            subtitle="Milliseconds per draw. Shorter is faster",
            legend=(
                (("fastlca_soft", "other_soft"), "drawing the amounts, the same for every solver"),
                (("fastlca", "other"), "the solve and the rest"),
            ),
            panels=(bars.Panel("BAFU:2026 v2", "", tuple(rows)),),
            footer=(f"{machine}, one thread",),
            unit=" ms",
        ),
        file,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--draws", type=int, default=300)
    parser.add_argument(
        "--graph", type=Path, help="writes the graph to this SVG file, and one for dark pages"
    )
    parser.add_argument("--machine", default=platform.machine(), help="its name, for the graph")
    parser.add_argument("--way", choices=LABELS, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.way:
        print(json.dumps(run(arguments.way, arguments.folder, arguments.draws)))
        return

    installed = {"pardiso": bc.PYPARDISO, "umfpack": bc.UMFPACK, "klu": bc.KLU}
    ways = [way for way in LABELS if installed.get(way, True)]
    results = {way: run_in_own_process(way, arguments.folder, arguments.draws) for way in ways}
    reference = "umfpack" if installed["umfpack"] else "enable"
    differences = largest_differences(results, reference)

    solvers = {"pardiso": "pypardiso", "umfpack": "scikit-umfpack", "klu": "pyklu"}
    packages = ["bw2calc", "fastlca", "scipy", "numpy"]
    packages += [package for way, package in solvers.items() if installed[way]]
    print(f"{platform.system()} {platform.machine()}, Python {platform.python_version()}")
    print(", ".join(f"{package} {version(package)}" for package in packages))
    print(f"{arguments.draws} draws after {WARM_UP} for warming up, seed {SEED}, one thread:")
    print(" ".join(f"{name}={value}" for name, value in ONE_THREAD.items()))
    difference = f"largest difference of a score from {LABELS[reference]}"
    print(f"\n| way | ms per draw | this / enable() | {difference} |")
    print("|---|---:|---:|---:|")
    for way, result in results.items():
        ratio = result.seconds / results["enable"].seconds
        compared = f"{ratio:.1f} | {differences[way]:.0e}" if way in differences else " | "
        print(f"| {LABELS[way]} | {result.seconds * 1000:.1f} | {compared} |")
    if arguments.graph:
        draw_graph(results, arguments.machine, arguments.graph)


if __name__ == "__main__":
    main()
