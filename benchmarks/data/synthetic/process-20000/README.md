# Synthetic process database, 20,000 processes

A random matrix with the shape of a large process database: a column has 12 entries on average,
a few products (electricity, transport) are bought by most processes, about 40% of the processes
buy from each other in one large loop, and the amounts span many orders of magnitude.

It is made by the generator in `crates/solver/src/synth.rs`, which the tests of the solver use
too, from the seed in `pipeline.py`. It has the same pattern on every machine, and the same values
up to rounding. Nothing is downloaded, and there is no license to follow.

```bash
uv run bench data build synthetic/process-20000
```

There is no B or C, and nothing published to compare it with.
