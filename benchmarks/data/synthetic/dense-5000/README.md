# Synthetic matrix with 1% of its entries, 5,000 columns

A random matrix with 1% of its entries, spread evenly. No database looks like this. It has no
structure that a sparse solver can use, so its factors are almost dense: a hard case.

It is made by the generator in `crates/solver/src/synth.rs`, which the tests of the solver use
too, from the seed in `pipeline.py`. It has the same pattern on every machine, and the same values
up to rounding. Nothing is downloaded, and there is no license to follow.

```bash
uv run bench data build synthetic/dense-5000
```

There is no B or C, and nothing published to compare it with.
