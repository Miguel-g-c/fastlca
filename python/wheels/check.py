"""A check of an installed wheel, run by build.sh in a fresh environment. With numpy
imported first, factorizations on several threads must leave numpy's BLAS at the thread count
it had. With a bundled OpenBLAS (Linux, Windows), the solver must also be seen to set the count
of its own copy while it factorizes. Prints what threadpoolctl shows. Needs numpy, scipy
and threadpoolctl."""

import threading
import time
from pathlib import Path

import numpy as np  # first, as in a program that uses numpy before fastlca
import scipy.sparse as sp
from threadpoolctl import threadpool_info

import fastlca


def blas():
    """The BLAS libraries of the process: {path: (implementation, version, threads)}."""
    return {
        i["filepath"]: (i["internal_api"], i.get("version"), i["num_threads"])
        for i in threadpool_info()
        if i["user_api"] == "blas"
    }


def is_ours(path):
    return Path(path).parent.name == "fastlca.libs"


def show(label, libs):
    for path, (api, version, threads) in libs.items():
        print(
            f"{label:6s} {'fastlca' if is_ours(path) else 'other  '} {Path(path).name}: {api} {version}, {threads} threads"
        )


def factorize_and_sample(a, solver_threads, times=3):
    """Factorizes `a` on `solver_threads` threads `times` times while a second thread reads the
    thread counts of every BLAS: {path: the counts seen}."""
    seen = {}
    done = threading.Event()

    def sample():
        while not done.is_set():
            for path, (_, _, threads) in blas().items():
                seen.setdefault(path, set()).add(threads)
            time.sleep(0.001)

    sampler = threading.Thread(target=sample)
    sampler.start()
    try:
        for _ in range(times):
            f = fastlca.factorized(a, threads=solver_threads)
    finally:
        done.set()
        sampler.join()
    x = f(np.ones(a.shape[0]))
    assert np.abs(a @ x - 1.0).max() < 1e-9
    return seen


print("fastlca", fastlca.__version__, "numpy", np.__version__)
before = blas()
show("before", before)
# A BLAS starts with one thread per core. Only a count that none of them starts with shows that the
# solver set it.
starting_counts = {threads for _, _, threads in before.values()}
solver_threads = next(count for count in (4, 3, 2) if count not in starting_counts)
# a dense matrix: one large front, which the solver gives to the BLAS
rng = np.random.default_rng(5)
n = 2500
a = sp.csc_matrix(-rng.random((n, n)) / n + np.eye(n) * 1.5)
ours = [p for p in before if is_ours(p)]
for attempt in range(1, 4):
    seen = factorize_and_sample(a, solver_threads)
    print(
        f"seen during factorizations on {solver_threads} threads (attempt {attempt}):",
        {Path(p).name: sorted(c) for p, c in seen.items()},
    )
    for path, counts in seen.items():
        if not is_ours(path):
            assert counts == {before[path][2]}, (
                f"the thread count of {path} changed while fastlca factorized"
            )
    # the solver's control found its copy: seen at a count other than the starting one
    if not ours or any(seen.get(p, set()) - {before[p][2]} for p in ours):
        break
else:
    raise AssertionError(
        "the thread count of fastlca's OpenBLAS never changed while it factorized: no thread control"
    )
after = blas()
show("after", after)
others = lambda libs: {p: v for p, v in libs.items() if not is_ours(p)}
assert others(before) == others(after), "the thread count of numpy's BLAS changed"
print(
    "the BLAS of numpy has the thread count it had"
    + ("; the solver sets the count of its own OpenBLAS" if ours else "")
)
