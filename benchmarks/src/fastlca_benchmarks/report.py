"""A result file as Markdown tables."""

import json
from collections.abc import Callable, Iterable
from pathlib import Path

import click

REFERENCE = "fastlca-f64"

Column = tuple[str, Callable[[dict], str | float | None]]


def report(path: Path) -> str:
    header, lines = read(path)
    parts = [_method(header)]
    groups: dict[tuple, list[dict]] = {}
    for line in lines:
        groups.setdefault((line["matrix"], line["workload"], line["threads"]), []).append(line)
    for (matrix, workload, threads), group in groups.items():
        size = f"n = {group[0]['n']:,}, {group[0]['nonzeros']:,} nonzeros"
        title = f"## {matrix}: {workload}, {threads} thread{'s' if threads > 1 else ''}"
        parts += [title, size, _table(workload, group), *_notes(workload, group, threads)]
    parts += ["## Credits", "\n".join(_credits(header["credits"]))]
    return "\n\n".join(parts) + "\n"


def read(path: Path) -> tuple[dict, list[dict]]:
    try:
        header, *lines = map(json.loads, path.read_text().splitlines())
        if "machine" in header:
            return header, lines
    except ValueError:
        pass
    raise click.ClickException(f"{path} is not a result file of `bench run`")


def _method(header: dict) -> str:
    machine, program, settings = header["machine"], header["program"], header["settings"]
    memory = f"{machine['memory_gb']} GB, " if machine["memory_gb"] else ""
    return f"""# Benchmark results

- Machine: {machine["processor"]}, {machine["cores"]} cores, {memory}{machine["system"]}
- Program: fastLCA {program["fastlca"]} ({program["source"]}), SuiteSparse \
{program["suitesparse"]}, BLAS: {program["blas"]}
- Date: {header["date"]}
- Times: one process for each measurement. The time of a phase of `solve` is the best of \
{settings["repetitions"]}, and of 10 or more for one solve. In brackets: the time divided by that \
of `{REFERENCE}` with the same threads. Above 1, the solver is slower.
- Threads: every solver has the same number, its BLAS included. What a solver cannot share \
between threads runs on one: all of KLU, every solve of UMFPACK, and the analysis of UMFPACK and \
faer. In `inverse` and `monte-carlo`, the threads work side by side on other columns or draws.
- Solves: `fastlca-f64` and `fastlca-mixed` check their solves and refine those that fail. \
`umfpack` refines each solve in up to two steps, and `pardiso` those where it had to change a \
pivot. `-irstep0` and `-irstep1` are UMFPACK with at most this many steps, and `-refined` adds one \
step to a solver that has none. The others give what comes from the factors. Compare the solvers \
that have a similar backward error.
- Backward error: the largest |b - A x| / (|A| |x| + |b|) of the rows. Rows with nothing but \
rounding noise are measured against the largest |x|, as UMFPACK and MUMPS do.
- Relative differences: the largest between two ways to the same result. In `sensitivity`, one way \
changes an exchange a little and solves again. That magnifies the error of the solves, most for \
exchanges that hardly matter to the score."""


def _table(workload: str, group: list[dict]) -> str:
    columns = COLUMNS[workload]
    reference = next(
        (line for line in group if line["solver"] == REFERENCE and line["status"] == "ok"), None
    )
    rows = [["solver", *(name for name, _ in columns)], ["---"] * (len(columns) + 1)]
    for line in group:
        if line["status"] == "ok":
            cells = [_cell(value, line, reference) for _, value in columns]
        else:
            cells = [f"{line['status']}: {line['reason']}", *[""] * (len(columns) - 1)]
        rows.append([f"`{line['solver']}`", *cells])
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def _cell(value: Callable, line: dict, reference: dict | None) -> str:
    """Text as it is; seconds with their ratio."""
    found = value(line)
    if not isinstance(found, float):
        return found or "n/a"
    base = value(reference) if reference else None
    return seconds(found) + (f" ({found / base:.2f})" if base else "")


def seconds(value: float) -> str:
    """With three digits, zeros included: 2.90 s, 40.0 ms, 796 µs."""
    unit, size = ("s", 1) if value >= 1 else ("ms", 1e-3) if value >= 1e-3 else ("µs", 1e-6)
    return f"{value / size:#.3g}".rstrip(".") + f" {unit}"


def _backward_error(line: dict) -> str:
    return f"{max(line['solve_resid'], line['tsolve_resid']):.1e}"


def _factor_nonzeros(line: dict) -> str | None:
    count = line["lu_nnz"]  # faer does not say
    return f"{count:,}" if isinstance(count, int) else None


def _draws_per_second(line: dict) -> str:
    return f"{line.get('mc_throughput_per_s', 1 / line['mc_iter_s']):,.0f}"


COLUMNS: dict[str, list[Column]] = {
    "solve": [
        # LAPACK has none
        ("analysis", lambda r: None if r["solver"].startswith("lapack") else r["analyze_min_s"]),
        ("factorization", lambda r: r["factor_min_s"]),
        ("refactorization", lambda r: r["refactor_min_s"]),
        ("one solve", lambda r: r["solve_min_s"]),
        ("one transposed solve", lambda r: r["tsolve_min_s"]),
        ("32 transposed solves", lambda r: r["intensities_min_s"]),
        ("nonzeros of the factors", _factor_nonzeros),
        ("backward error", _backward_error),
        ("peak memory", lambda r: f"{r['peak_rss_mb']:,.0f} MB"),
    ],
    "inverse": [
        ("inverse", lambda r: r["inverse_s"]),
        ("peak memory", lambda r: f"{r['peak_rss_mb']:,.0f} MB"),
    ],
    "monte-carlo": [
        ("one draw", lambda r: r["mc_iter_s"]),
        ("draws per second", _draws_per_second),
        ("largest backward error", lambda r: f"{r['mc_worst_resid']:.1e}"),
    ],
    "upstream": [
        ("a solve for each node", lambda r: r["tree_per_node_solves_s"]),
        (
            "from the intensities",
            lambda r: r["intensities_all_q_s"] + r["tree_from_intensities_s"],
        ),
        ("relative difference of the two", lambda r: f"{r['rel_diff']:.1e}"),
    ],
    "sensitivity": [
        ("every exchange, from two solves", lambda r: r["gradient_all_s"]),
        (
            "a refactorization and a solve for each",
            lambda r: r["all_by_finite_differences_est_s"],
        ),
        ("relative difference of the two", lambda r: f"{r['fd_check_worst_rel_err']:.1e}"),
    ],
}


def _notes(workload: str, group: Iterable[dict], threads: int) -> list[str]:
    done = [line for line in group if line["status"] == "ok"]
    if not done:
        return []
    if workload == "inverse":
        notes = (
            "The time starts from the factors: the factorization is not in it, and neither are the "
            "copies of the factors that KLU needs for each thread. `lapack` has a routine "
            "for the inverse. The others solve for 64 columns at a time, fastLCA in the order "
            "that it recommends."
        )
        partial = [r for r in done if r["inverse_cols"] < r["n"]]
        names = ", ".join(f"`{r['solver']}`" for r in partial)
        columns = partial[0]["inverse_cols"] if partial else 0
        return [notes, *([f"{names}: extrapolated from {columns} columns."] if partial else [])]
    if workload == "monte-carlo":
        note = (
            "One draw is a refactorization and a solve on one thread, without the random numbers."
        )
        together = f" The draws per second are those of {threads} threads together."
        return [note + (together if threads > 1 else "")]
    if workload == "sensitivity":
        note = (
            "The time for a refactorization and a solve for each exchange is estimated from three "
            "exchanges. The difference is that of their finite differences."
        )
        return [note]
    return []


def _credits(credits: dict[str, str | None]) -> list[str]:
    own = "a matrix of your own. Give the credit its license asks for."
    return [f"- {name}: {credit or own}" for name, credit in credits.items()]
