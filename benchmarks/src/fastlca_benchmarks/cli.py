"""The command line, `bench`."""

from dataclasses import replace
from datetime import datetime
from pathlib import Path

import click

from . import bars, datasets, runner
from . import chart as charts
from .compare import compare as compare_builds
from .report import report as make_report

FILE = click.Path(exists=True, dir_okay=False, path_type=Path)
QUICK = runner.Settings(repetitions=1, inverse_columns=64, draws=8, timeout=120)
QUICK_SOLVERS = (
    "fastlca-f64",
    "fastlca-f64-nocheck",
    "fastlca-mixed",
    "umfpack",
)


@click.group()
def main() -> None:
    """Measures fastLCA against other solvers on LCA and input-output databases."""


@main.group()
def data() -> None:
    """Get the databases and turn them into matrices."""


@data.command("list")
def list_datasets() -> None:
    """Show every dataset, and whether it is ready to run."""
    row = "{:28} {:22} {:>8} {:>12}  {}"
    click.echo(row.format("dataset", "access", "n", "nonzeros", "state"))
    for pipeline in datasets.pipelines():
        size = pipeline.summary or {}
        n, nonzeros = (f"{size[k]:,}" if size else "" for k in ("n", "nonzeros"))
        click.echo(row.format(pipeline.id, pipeline.dataset.access, n, nonzeros, pipeline.state()))


@data.command()
@click.argument("ids", nargs=-1, required=True)
def fetch(ids: tuple[str, ...]) -> None:
    """Download the files of the datasets IDS."""
    for pipeline in datasets.pipelines(ids):
        dataset = pipeline.dataset
        click.echo(f"{pipeline.id}: {dataset.title}\nlicense: {dataset.license}")
        by_hand = datasets.fetch(pipeline)
        if by_hand:
            click.echo(f"\nDownload these files yourself. The page is\n  {dataset.page}")
            for file in by_hand:
                optional = " (optional: published results, to check the matrix)"
                click.echo(f"  {file.name}{optional if file.optional else ''}")
                if file.url:
                    click.echo(f"    {file.url}")
            click.echo(f"and put them, with these names, in\n  {datasets.shown(pipeline.raw)}")
        else:
            click.echo("every file is here")


@data.command()
@click.argument("ids", nargs=-1)
@click.option("--all", "every", is_flag=True, help="Every dataset whose files are here.")
def build(ids: tuple[str, ...], every: bool) -> None:
    """Build, check and write the matrices of the datasets IDS."""
    if bool(ids) == every:
        raise click.UsageError("name the datasets, or use --all")
    for pipeline in datasets.pipelines(ids):
        if every and pipeline.state() == "to download":
            click.echo(f"{pipeline.id}: left out, its files are not here")
            continue
        matrices, verified = datasets.build(pipeline)
        a = matrices.technosphere
        click.echo(f"{pipeline.id}: n = {a.shape[0]:,}, {a.nnz:,} nonzeros")
        for what, count in matrices.counts.items():
            click.echo(f"  {what}: {count:,}")
        click.echo(f"  {verified}")


def choose_matrices(ids: tuple[str, ...], file: Path | None) -> list[runner.Matrix]:
    """The datasets with these ids and the file. Without either, every dataset that is built."""
    chosen = [] if file and not ids else datasets.pipelines(ids)
    ready = [p for p in chosen if p.summary]
    if ids and len(ready) < len(chosen):
        names = " ".join(p.id for p in chosen if not p.summary)
        raise click.ClickException(f"not built yet: uv run bench data build {names}")
    matrices = [runner.Matrix(p.id, p.matrix, p.dataset.credit) for p in ready]
    if file:
        matrices.append(runner.Matrix(file.stem, file, None))
    if not matrices:
        raise click.ClickException("no dataset is built. See: uv run bench data list")
    return matrices


@main.command()
@click.argument("ids", nargs=-1)
@click.option("--matrix", type=FILE, help="A `.csc` file of your own.")
@click.option("--solver", "names", multiple=True, help="Repeat it for several. Default: all.")
@click.option("--threads", multiple=True, type=click.IntRange(1), default=(1,), show_default=True)
@click.option(
    "--workload",
    "workloads",
    multiple=True,
    type=click.Choice(runner.WORKLOADS),
    default=(runner.SOLVE,),
    show_default=True,
)
@click.option("--quick", is_flag=True, help="A first look: one repetition, fastLCA and UMFPACK.")
@click.option("--reps", "repetitions", type=click.IntRange(1), help="Of each phase.  [default: 5]")
@click.option("--inverse-columns", type=click.IntRange(1), help="Solved for.  [default: 512]")
@click.option("--draws", type=click.IntRange(1), help="Of the Monte Carlo.  [default: 100]")
@click.option("--timeout", type=click.IntRange(1), help="Seconds a process.  [default: 1800]")
@click.option("--binary", type=FILE, help="A program to measure.  [default: built from here]")
@click.option("--output", type=click.Path(path_type=Path), help="The result file.")
def run(ids, matrix, names, threads, workloads, quick, binary, output, **given) -> None:
    """Measure the solvers on the datasets IDS, or on every dataset that is built."""
    matrices = choose_matrices(ids, matrix)
    known = runner.solvers(binary or runner.build_program())
    if unknown := [name for name in names if name not in (*known, "fastlca-mixed-nocheck")]:
        raise click.ClickException(f"no solver {', '.join(unknown)}. There are: {', '.join(known)}")
    names = names or (QUICK_SOLVERS if quick else tuple(known))
    chosen = {key: value for key, value in given.items() if value is not None}
    settings = replace(QUICK if quick else runner.Settings(), **chosen)
    output = output or datasets.BENCHMARKS / "results" / f"{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    lines = runner.run(binary, matrices, workloads, names, threads, settings, output)
    failed = 0
    for line in lines:
        what = "{matrix} {workload} {solver}, {threads} thread(s): {status}".format(**line)
        click.echo(what + (f", {line['reason']}" if "reason" in line else ""))
        failed += line["status"] == "error"
    click.echo(f"\nresults: {datasets.shown(output)}")
    click.echo(f"tables:  uv run bench report {datasets.shown(output)}")
    if failed:
        raise click.ClickException(f"{failed} measurements failed")


@main.command()
@click.argument("file", type=FILE)
def report(file: Path) -> None:
    """Print a result file as Markdown tables."""
    click.echo(make_report(file), nl=False)


@main.command()
@click.argument("files", type=FILE, nargs=-1, required=True)
@click.option("--dataset", "ids", multiple=True, help="Repeat it for several. Default: all.")
@click.option(
    "--phase",
    "names",
    type=click.Choice(tuple(charts.PHASES)),
    multiple=True,
    help="first: analysis, factorization and one solve. next: one more solve.  [default: both]",
)
@click.option("--output", type=click.Path(path_type=Path), help="The SVG file.")
def chart(files, ids, names, output) -> None:
    """Compare each library with its default and with its fastest settings.

    FILES are results of `bench run` with the workload `solve`, made on one machine. The fastest
    settings are chosen among those as accurate as fastLCA: a backward error of 1e-13 or less.
    Prints Markdown tables, and with --output draws them, also as <name>-dark.svg for a dark page.
    """
    results = charts.load(files, ids)
    phases = [charts.PHASES[name] for name in names or charts.PHASES]
    for phase in phases:
        click.echo(f"{charts.table(results, phase)}\n\nThe fastest settings:\n")
        click.echo(f"{charts.settings(results, phase)}\n")
    if output:
        written = bars.write(charts.figure(results, phases), output)
        click.echo("graphs: " + ", ".join(datasets.shown(path) for path in written))


@main.command()
@click.argument("base", type=FILE)
@click.argument("head", type=FILE)
@click.argument("ids", nargs=-1)
@click.option("--matrix", type=FILE, help="A `.csc` file of your own.")
@click.option("--threads", type=click.IntRange(1), default=1, show_default=True)
@click.option(
    "--rounds",
    type=click.IntRange(2),
    default=6,
    show_default=True,
    help="An even number: the build that goes first alternates.",
)
@click.option(
    "--max-load",
    type=float,
    default=1.5,
    show_default=True,
    help="Before a round, wait until the load of the machine is below it.",
)
@click.pass_context
def compare(context, base, head, ids, matrix, threads, rounds, max_load) -> None:
    """Time two builds of the benchmark program in turns, and compare their answers.

    BASE and HEAD are `target/release/fastlca-benchmark` of two checkouts. Exit code 1: other
    bits, or a failed solve. 3: a phase is more than 2% slower, in the median and the best time.
    """
    if base.samefile(head):
        raise click.UsageError("BASE and HEAD are the same file")
    if rounds % 2:
        raise click.UsageError("--rounds has to be even, so that each build goes first as often")
    repetitions = {p.id: p.dataset.repetitions for p in datasets.pipelines()}
    matrices = [(m, repetitions.get(m.name, 25)) for m in choose_matrices(ids, matrix)]
    builds = (base.resolve(), head.resolve())
    context.exit(compare_builds(builds, matrices, threads, rounds, max_load))
