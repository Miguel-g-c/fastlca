# Types of the extension module (python/src/lib.rs). The docstrings are in the module itself.
from collections.abc import Sequence
from typing import Any, final

import numpy as np
from numpy.typing import ArrayLike, NDArray
from typing_extensions import TypeAlias

# A square scipy.sparse matrix or array; anything with `tocsc()`, `shape` and real values.
_Sparse: TypeAlias = Any

__all__ = [
    "Factorized",
    "__version__",
    "clear_caches",
    "factorized",
    "monte_carlo",
    "solve",
    "tune_allocator",
]

__version__: str

@final
class Factorized:
    def solve(self, /, b: ArrayLike, transpose: bool = False) -> NDArray[np.float64]: ...
    def __call__(self, /, b: ArrayLike) -> NDArray[np.float64]: ...
    def refactor(self, /, matrix: _Sparse) -> None: ...
    def solve_perturbed(
        self,
        /,
        matrix: _Sparse,
        b: ArrayLike,
        tolerance: float = 1e-12,
        max_preconditioner_solves: int = 200,
    ) -> tuple[NDArray[np.float64] | None, int]: ...
    def solve_perturbed_batch(
        self,
        /,
        matrices: Sequence[_Sparse],
        b: ArrayLike,
        tolerance: float = 1e-12,
        max_preconditioner_solves: int = 200,
    ) -> tuple[NDArray[np.float64], list[bool], int]: ...
    @property
    def info(self) -> str: ...

def factorized(
    matrix: _Sparse,
    precision: str = "f64",
    threads: int = 1,
    check: bool = True,
    check_tolerance: float = 1e-10,
    check_finite: bool = True,
) -> Factorized: ...
def solve(
    matrix: _Sparse,
    b: ArrayLike,
    precision: str = "mixed",
    threads: int = 1,
    transpose: bool = False,
    check: bool = True,
    check_tolerance: float = 1e-10,
    check_finite: bool = True,
) -> tuple[NDArray[np.float64], str]: ...
def monte_carlo(
    matrix: _Sparse,
    rows: ArrayLike,
    cols: ArrayLike,
    scale: ArrayLike,
    demand: ArrayLike,
    weights: ArrayLike,
    draws: int,
    seed: int = 0,
    threads: int = 1,
    precision: str = "mixed",
    check: bool = True,
    check_finite: bool = True,
) -> tuple[NDArray[np.float64], tuple[int, int, float, int, str | None]]: ...
def clear_caches() -> None: ...
def tune_allocator() -> bool: ...
