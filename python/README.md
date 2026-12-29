# fastlca

fastlca solves the sparse linear systems of life cycle assessment (LCA) and input-output
models. The solver is written in Rust and takes `scipy.sparse` matrices.

It is made for technology matrices, not for every sparse matrix. By default it checks its
solves against the matrix, and raises an error when an answer cannot be trusted.

## Install

```sh
pip install fastlca
```

It needs Python 3.10 or later, numpy and scipy. Wheels are built for macOS on Apple silicon, for
Windows on x86-64, and for Linux on x86-64 and ARM64 (glibc 2.28 or later). Elsewhere pip builds it
from source, which needs Rust 1.89 or later and a BLAS with LAPACK
([how to choose one](https://github.com/Miguel-g-c/fastlca/blob/main/crates/solver/BLAS.md)).

## Use

```python
import numpy as np
import scipy.sparse as sp

import fastlca

# a technology matrix: each process makes one unit of its product and uses some of the others
A = sp.csc_matrix(
    np.array(
        [
            [1.0, -0.2, 0.0],
            [-0.5, 1.0, -0.1],
            [0.0, -0.3, 1.0],
        ]
    )
)
demand = np.array([1.0, 0.0, 0.0])

f = fastlca.factorized(A)  # factorize once
x = f(demand)  # solve A x = demand
assert np.allclose(A @ x, demand)
Y = f.solve(np.eye(3), transpose=True)  # solve A^T Y = I, many columns at once
assert np.allclose(A.T @ Y, np.eye(3))

B = A * 1.01  # new values, the same sparsity pattern
f.refactor(B)  # a numeric refactorization only
assert np.allclose(B @ f(demand), demand)

x, how = fastlca.solve(A, demand)  # one solve, the cheapest way
assert np.allclose(A @ x, demand)
print(how)  # "gmres", "new_factorization", "kept_factors", ...
```

`solve` tries GMRES without a factorization the first time it sees a matrix, factorizes it the
second time, and then keeps the factors. `monte_carlo` samples lognormal values of the matrix and
solves the draws. The docstrings say more.

## Options

```python
import numpy as np
import scipy.sparse as sp

import fastlca

A = sp.diags([np.full(9, -0.3), np.ones(10), np.full(9, -0.2)], [-1, 0, 1], format="csc")
b = np.ones(10)

x = fastlca.factorized(A, check=False)(b)  # what the factors give, unchecked
x = fastlca.factorized(A, check_tolerance=1e-15)(b)  # refined to rounding level
x = fastlca.factorized(A, check_finite=False)(b)  # no scan for NaN and infinity
x = fastlca.factorized(A, threads=-1)(b)  # every core
assert np.allclose(A @ x, b)
```

- `check=False` is faster. Use it only with databases the solver is known to handle: a wrong
  answer is then not noticed.
- `check_tolerance=1e-15` is slower and more accurate than the default, 1e-10.
- `precision` is `"f64"` by default in `factorized`, and `"mixed"` in `solve` and `monte_carlo`:
  factors in single precision, solves refined in double.
- `threads` is 1 by default, and `-1` is every core. Solutions with different counts can differ in the
  last bits, and by more in mixed precision.
- A singular matrix raises `numpy.linalg.LinAlgError`, and a NaN or an infinity `ValueError`.

## On Linux

- Call `fastlca.tune_allocator()` once if your program makes many new factorizations on several
  threads. glibc then keeps freed memory for the whole process: faster, for a higher peak.
- The wheel brings its own OpenBLAS, apart from numpy's. The solver sets the thread count of that
  copy while it factorizes. The licenses of what the wheel brings are in
  `fastlca/LICENSES_bundled.txt`. `LICENSES_rust.txt` and `LICENSE_AMD.txt` have those of the code
  the solver is built from.

License: MPL-2.0.
