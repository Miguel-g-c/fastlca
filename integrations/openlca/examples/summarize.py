"""Prints a table of the times of UpstreamTreeTiming.java and draws them. Started by in_container.sh.

usage: summarize.py TIMES.tsv SYSTEM GRAPH.svg

PYTHONPATH has benchmarks/src, for the graph.
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from fastlca_benchmarks import bars

NAMES = {"umfpack": "olca-core + UMFPACK", "fastlca": "olca-core + fastLCA"}
COLORS = {"umfpack": "other", "fastlca": "fastlca"}
COUNTS = ("processes", "nodes", "solves")
SECONDS = ("calculation", "tree", "solves of the tree")


def main(times_file, system, graph_file):
    # {(library, tree): the rows of its repetitions}
    rows = defaultdict(list)
    with open(times_file) as lines:
        for library, _turn, _repetition, tree, *numbers in csv.reader(lines, delimiter="\t"):
            rows[library, int(tree)].append([float(number) for number in numbers])
    trees = sorted({tree for _, tree in rows})
    # {(library, column): the median of the repetitions, for each tree}
    values = {
        (library, name): [median(row[i] for row in rows[library, tree]) for tree in trees]
        for library in NAMES
        for i, name in enumerate(COUNTS + SECONDS)
    }

    print(f"\nmedian of {len(trees)} trees (smallest to largest)\n")
    print("| | " + " | ".join(NAMES.values()) + " | UMFPACK / fastLCA |")
    print("|---|---:|---:|---:|")
    for name in COUNTS + SECONDS:
        counts = name in COUNTS
        both = [values[library, name] for library in NAMES]
        cells = [spread(column, ",.0f" if counts else ".2f") for column in both]
        cells.append("" if counts else spread([a / b for a, b in zip(*both)], ".1f"))
        print(f"| {name if counts else name + ', s'} | " + " | ".join(cells) + " |")
    bars.write(figure(values, system), Path(graph_file))


def spread(numbers, form):
    return f"{median(numbers):{form}} ({min(numbers):{form}} to {max(numbers):{form}})"


def figure(values, system):
    """Two bars, the seconds for all the trees, with the part that no library changes first."""
    rows = []
    for library, name in NAMES.items():
        total = sum(values[library, "tree"])
        solves = sum(values[library, "solves of the tree"])
        color = COLORS[library]
        parts = (bars.Segment(total - solves, f"{color}_soft"), bars.Segment(solves, color))
        rows.append(bars.Row(name, (bars.Bar(parts, f"{total:.1f} s"),)))
    trees = len(values["umfpack", "tree"])
    return bars.Figure(
        title="Upstream trees in openLCA",
        subtitle=f"Seconds for {trees} trees, after the calculation. Shorter is faster",
        legend=(
            (("fastlca_soft", "other_soft"), "openLCA's own work"),
            (("fastlca", "other"), "the solves"),
        ),
        panels=(bars.Panel("BAFU:2026 v2", "", tuple(rows)),),
        footer=(f"{system}, one thread",),
        unit=" s",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
