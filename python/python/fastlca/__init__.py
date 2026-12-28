"""fastLCA: fast sparse solvers for LCA technology matrices.

In short:

    import fastlca
    solve = fastlca.factorized(A)                 # scipy.sparse, square
    x = solve(b)                                  # A x = b
    y = solve.solve(C, transpose=True)            # Aᵀ Y = C, many columns at once
    solve.refactor(A_new)                         # same pattern, new values
    x, how = fastlca.solve(A, b)                  # one solve; GMRES if it pays, else LU

    fastlca.tune_allocator()                      # Linux: glibc keeps freed memory (see its docstring)
"""

from ._native import (
    Factorized,
    __version__,
    clear_caches,
    factorized,
    monte_carlo,
    solve,
    tune_allocator,
)

__all__ = [
    "Factorized",
    "__version__",
    "clear_caches",
    "factorized",
    "monte_carlo",
    "solve",
    "tune_allocator",
]
