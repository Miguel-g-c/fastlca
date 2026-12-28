# The `bench` command

`uv run bench` gets the databases, times the solvers on them and shows the results. These are the
common uses. `uv run bench <command> --help` has every option.

[README.md](README.md) says how to set it up. Run it in this folder.

## Get a database

```bash
uv run bench data list                       # every database, and whether it is ready
uv run bench data fetch useeio/2.6.0         # downloads it, or says where to get it
uv run bench data build useeio/2.6.0         # makes its matrices and checks them
uv run bench data build --all                # every database whose files are here
```

## Time the solvers

```bash
uv run bench run useeio/2.6.0 --quick        # a first look: one repetition, a few solvers
uv run bench run useeio/2.6.0                # every solver
uv run bench run useeio/2.6.0 bafu/2026-v2 --reps 21 --output results/mine.jsonl
```

`run` builds the program, times one solver after the other, and prints the name of the result file.
For numbers to publish, close every other program first.

Some solvers only, on one and on four threads:

```bash
uv run bench run exiobase/3.8.2 --solver fastlca-f64 --solver umfpack --threads 1 --threads 4
```

Something else than a solve:

```bash
uv run bench run bafu/2026-v2 --workload monte-carlo --draws 200
```

A matrix of your own, as a `.csc` file ([how to make one](README.md#your-own-matrix)):

```bash
uv run bench run --matrix mine.csc
```

## Show the results

```bash
uv run bench report results/mine.jsonl       # every measurement, as Markdown tables
uv run bench chart results/mine.jsonl        # each library with its default and its fastest settings
uv run bench chart results/mine.jsonl --output mine.svg      # the same as a graph
uv run bench chart results/*.jsonl --dataset bafu/2026-v2 --phase first --output bafu.svg
```

`chart` also writes `mine-dark.svg`, for a page with a dark background.

## Compare two builds

```bash
uv run bench compare ../../before/target/release/fastlca-benchmark ../target/release/fastlca-benchmark
```

It times both in turns, prints the ratio for each phase, and says whether the answers have the same bits.
