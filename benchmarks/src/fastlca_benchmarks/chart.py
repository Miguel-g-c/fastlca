"""Every library with its default settings, and with its fastest ones that are as accurate as
fastLCA: as a Markdown table and as a bar chart."""

from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import click

from . import bars, datasets
from .report import read, seconds

NAMES = {
    "fastlca": "fastLCA",
    "umfpack": "UMFPACK",
    "klu": "KLU",
    "pardiso": "PARDISO",
    "faer": "faer",
    "lapack": "LAPACK",
}
# fastLCA refines a solve that its check refuses toward this backward error (Options::check).
# Its unrefined solves are below it on every database here
ACCURATE = 1e-13
# where the axis ends: the time of fastLCA times this. A longer bar is cut, with its number
LIMIT = 10


class Phase(NamedTuple):
    title: str
    short: str
    time: Callable[[dict], float]


PHASES = {
    "first": Phase(
        "Time to the first result",
        "first result",
        lambda r: r["analyze_min_s"] + r["factor_min_s"] + r["solve_min_s"],
    ),
    "next": Phase(
        "Time for each further result", "each further result", lambda r: r["solve_min_s"]
    ),
}


class Library(NamedTuple):
    """The measurements of a library on one matrix. None: it has none that is right."""

    default: dict | None
    fastest: dict | None


def error(line: dict) -> float:
    return max(line["solve_resid"], line["tsolve_resid"])


def compare(lines: list[dict], phase: Phase) -> dict[str, Library]:
    """The lines of one matrix, by library."""
    done = [line for line in lines if line["status"] == "ok"]
    found = {}
    for library in NAMES:
        own = [line for line in done if line["solver"].split("-")[0] == library]
        if own:
            default = "fastlca-f64" if library == "fastlca" else library
            accurate = [line for line in own if error(line) <= ACCURATE]
            found[library] = Library(
                next((line for line in own if line["solver"] == default), None),
                min(accurate, key=phase.time, default=None),
            )
    return found


class Results(NamedTuple):
    machine: str
    matrices: dict[str, list[dict]]  # by the name to show


def load(files: tuple[Path, ...], ids: tuple[str, ...]) -> Results:
    """The solves on one thread of some result files, which one program made on one machine."""
    headers, matrices = [], {}
    for file in files:
        header, lines = read(file)
        headers.append(header)
        for line in lines:
            if line["workload"] == "solve" and line["threads"] == 1:
                matrices.setdefault(line["matrix"], []).append(line)
    if any(h["machine"] != headers[0]["machine"] for h in headers):
        raise click.ClickException("the files are from more than one machine")
    if any(h["program"] != headers[0]["program"] for h in headers):
        raise click.ClickException("the files are from more than one program")
    if unknown := [name for name in ids if name not in matrices]:
        raise click.ClickException(f"no solve on one thread of {', '.join(unknown)}")
    titles = {p.id: p.dataset.title.split(",")[0] for p in datasets.pipelines()}
    return Results(
        headers[0]["machine"]["processor"],
        {titles.get(name, name): matrices[name] for name in ids or matrices},
    )


def table(results: Results, phase: Phase) -> str:
    """The times. A star marks those of a less accurate answer."""
    compared = {name: compare(lines, phase) for name, lines in results.matrices.items()}
    libraries = [key for key in NAMES if any(key in found for found in compared.values())]
    rows = [
        f"| {phase.title} | settings | " + " | ".join(NAMES[key] for key in libraries) + " |",
        "|---|---|" + "---:|" * len(libraries),
    ]
    for name, found in compared.items():
        both = [found.get(key, Library(None, None)) for key in libraries]
        rows.append(f"| {name} | default | " + " | ".join(_cell(b.default, phase) for b in both))
        rows[-1] += " |"
        rows.append("| | fastest | " + " | ".join(_cell(b.fastest, phase) for b in both) + " |")
    return "\n".join(rows)


def _cell(line: dict | None, phase: Phase) -> str:
    if line is None:
        return "none"
    return seconds(phase.time(line)) + (r" \*" if error(line) > ACCURATE else "")


def settings(results: Results, phase: Phase) -> str:
    """The name of the fastest settings of each library."""
    lines = []
    for name, lines_of_matrix in results.matrices.items():
        found = compare(lines_of_matrix, phase).values()
        chosen = ", ".join(f"`{both.fastest['solver']}`" for both in found if both.fastest)
        lines.append(f"- {name}: {chosen}")
    return "\n".join(lines)


def figure(results: Results, phases: list[Phase]) -> bars.Figure:
    """A panel for each matrix and phase. Several phases of a matrix are side by side."""
    several = len(phases) > 1
    panels = [
        _panel(name, lines, phase, several)
        for name, lines in results.matrices.items()
        for phase in phases
    ]
    less_accurate = f"* A less accurate answer: a backward error above {ACCURATE:.0e}"
    return bars.Figure(
        title="Time to solve a database" if several else phases[0].title,
        subtitle="As a multiple of the time of fastLCA with its default settings. Shorter is faster",
        legend=(
            (("fastlca_soft", "other_soft"), "default settings"),
            (("fastlca", "other"), "fastest settings that are as accurate as fastLCA"),
        ),
        panels=tuple(panels),
        footer=(f"{results.machine}, one thread. {less_accurate}",),
        unit="×",
        columns=len(phases) if several else min(2, len(panels)),
        limit=LIMIT,
    )


def _panel(name: str, lines: list[dict], phase: Phase, say_phase: bool) -> bars.Panel:
    found = compare(lines, phase)
    if "fastlca" not in found or not found["fastlca"].default:
        raise click.ClickException(f"{name}: no result of fastlca-f64 to compare with")
    unit = phase.time(found["fastlca"].default)
    rows = []
    for library, both in found.items():
        color = "fastlca" if library == "fastlca" else "other"
        drawn = []
        for line, shade in ((both.default, f"{color}_soft"), (both.fastest, color)):
            if line:
                ratio = phase.time(line) / unit
                star = "*" if error(line) > ACCURATE else ""
                drawn.append(bars.Bar((bars.Segment(ratio, shade),), _times(ratio) + star))
        rows.append(bars.Row(NAMES[library], tuple(drawn)))
    note = f"{phase.short}, " if say_phase else ""
    return bars.Panel(name, f"{note}1× = {seconds(unit)}", tuple(rows))


def _times(ratio: float) -> str:
    return f"{ratio:.1f}×" if ratio < 9.95 else f"{ratio:,.0f}×"
