# Upstream trees in openLCA, with UMFPACK and with fastLCA

`upstream_tree.sh` makes the same ten upstream trees with openLCA's calculation core (olca-core)
twice: with UMFPACK, the sparse solver that openLCA offers, and with fastLCA. The gain is where openLCA
reads many nodes, as in the Excel export of a tree. A tree on the screen needs about a hundred
solves, a fraction of a second with either library.

The median tree takes 4.6 s with UMFPACK and 1.2 s with fastLCA.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="upstream_tree-dark.svg">
  <img alt="Seconds for ten upstream trees with UMFPACK and with fastLCA" src="upstream_tree.svg">
</picture>

Median of the ten trees, and in brackets the smallest and the largest:

| | olca-core + UMFPACK | olca-core + fastLCA | UMFPACK / fastLCA |
|---|---:|---:|---:|
| processes | 4,418 (4,417 to 4,433) | 4,418 (4,417 to 4,433) |  |
| nodes | 5,416 (1,811 to 44,233) | 5,416 (1,811 to 44,233) |  |
| solves | 2,059 (1,033 to 2,612) | 2,059 (1,033 to 2,612) |  |
| calculation, s | 0.29 (0.29 to 0.30) | 0.24 (0.24 to 0.24) | 1.2 (1.2 to 1.2) |
| tree, s | 4.61 (2.33 to 5.93) | 1.18 (0.57 to 1.50) | 3.9 (3.8 to 4.1) |
| solves of the tree, s | 3.63 (1.82 to 4.61) | 0.38 (0.18 to 0.48) | 9.5 (9.3 to 9.9) |

`--repetitions 3`, one thread, ARM Linux in Docker on a Mac (Apple M6), Java 25. Your times will differ.

openLCA solves one linear system for each process it meets in a tree: the solves in the graph. The rest
is openLCA's own code, in Java.

## What this is not

- It is olca-core in a script, with no window, and it writes no Excel file.
- openLCA as you download it has neither library: it has OpenBLAS alone, and solves these systems
  as dense matrices. UMFPACK is an optional package of openLCA, because of its GPL license. This
  repository distributes none of it.
- An openLCA with MKL never loads fastLCA.

## Run it

You need Docker and the openLCA database "BAFU:2026 v2", free at
[openLCA Nexus](https://nexus.openlca.org/database/BAFU) after you register and accept its terms.

```bash
integrations/openlca/examples/upstream_tree.sh "BAFU-2026 v2.zolca" \
    b538bb59-b52c-37e9-8dbb-915ff5ec2f4f --graph upstream_tree.svg --machine "Apple M6"
```

The first run builds two Docker images, which stay. After that a run takes about three minutes. The
table above was made with `--repetitions 3`, which takes about three times as long. The long number
is the method Ecological Scarcity 2021; `--machine` names yours in the graph. The database is
unpacked inside a container that is removed at the end. The script prints counts, times and relative
differences, and no result.

## How it is measured

- Ten Swiss processes, at equal steps in the list sorted by UUID, linked with openLCA's defaults.
- The lazy calculation, openLCA's default, then the nodes that the Excel export writes with its
  default settings: 5 levels, and at least 0.00001% of the total.
- One thread. Each library runs in a Java machine of its own, two times, in turns, after a warm-up.
- UMFPACK refines each solution, which is its default and what openLCA uses. fastLCA checks each
  solve, and refines when the check asks for it. So both give results of the same accuracy.
- Before the timing, openLCA's own tests of its solvers have to pass with UMFPACK. After it, both
  libraries must give the same nodes, and results within 1e-9 of the total.
- On x86-64 the script uses openLCA's UMFPACK package (UMFPACK 5.7.8, OpenBLAS 0.3.10). openLCA has
  none for ARM, so there the script builds one from openLCA's source, with UMFPACK 6.3.2 and
  OpenBLAS 0.3.26 of Ubuntu 24.04.

Data: Life Cycle Inventory database of the Swiss Federal Administration, BAFU:2026, obtained from
openLCA Nexus (https://nexus.openlca.org/), provided by GreenDelta.
