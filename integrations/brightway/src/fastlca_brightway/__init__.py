"""Makes bw2calc solve with fastlca.

    import fastlca_brightway

    fastlca_brightway.enable()               # or precision="mixed"
    lca = bw2calc.LCA(...); lca.lci(); lca.lcia()

``enable()`` replaces the direct solves of ``LCABase`` (``_spsolve``) and the factorization
made by ``decompose_technosphere`` / ``lci(factorize=True)``. bw2calc then leaves its
PARDISO-specific paths unused. ``disable()`` undoes it.

One demand vector (``lci()``, ``redo_lci()``), with ``single_demand="auto"`` (default): a
matrix seen for the first time is solved by GMRES (Gauss–Seidel in supply-chain order)
without any factorization when that converges fast (it gives up early otherwise); the same
matrix seen again is factorized and the factors are kept for later calls.
``single_demand="lu"`` always factorizes.

Monte Carlo (``next(lca)`` with ``use_distributions=True``): every draw has the same
sparsity pattern, so the analysis is reused.

* ``monte_carlo_solver="refactor"`` (default): each draw is a new matrix, so it goes
  through the single-solve path above (GMRES, or refactorization and solve).
* ``monte_carlo_solver="gmres"``: no refactorization at all. Each draw is solved by GMRES
  preconditioned with the first draw's factors (to backward error ``gmres_tolerance``),
  falling back to a refactorization when a draw is too far from the preconditioner.
  ``lci()`` is solved the same way, and ``single_demand`` and ``precision`` don't apply to
  these solves.

``check`` (default True): solves are verified with one product with the matrix (of a
batch, and on a matrix with more than 64 entries per column, a sample), refined if
needed, and an error is raised when the accuracy cannot be reached. ``check=False``
returns what the factors give, which is faster; use it only with databases the solver is
known to handle. ``check_tolerance`` (default 1e-10) is the accuracy a solve must reach
without refinement; ``check_tolerance=1e-15`` refines every solve to rounding level, as
UMFPACK does, and is slower. ``check_finite`` (keyword only, default True) scans the
matrices and demands for NaN and infinity; False skips the scans. ``fastlca.factorized``
says more about the three.
"""

import pkgutil
from collections.abc import Callable
from typing import Any

import numpy as np
import scipy.sparse as sp
from fastlca import factorized
from fastlca import solve as _solve_once

__all__ = ["disable", "enable", "monte_carlo"]

# What `enable` replaces in bw2calc: (where, the name there). `lu_solver` is imported by name
# into several modules, so each of them holds its own.
_LCA_BASE = "bw2calc.lca_base.LCABase"
_FAST_SUPPLY = "bw2calc.fast_supply_arrays.FastSupplyArraysMixin"
_REPLACED = [
    (_LCA_BASE, "_spsolve"),
    (_LCA_BASE, "decompose_technosphere"),
    (_LCA_BASE, "_direct_solver"),
    (_FAST_SUPPLY, "_calculate_factorized"),
    ("bw2calc.utils", "lu_solver"),
    ("bw2calc.lca_base", "lu_solver"),
    ("bw2calc.fast_scores", "lu_solver"),
    ("bw2calc.fast_supply_arrays", "lu_solver"),
    ("bw2calc.iterative_lca", "lu_solver"),
]

# The members of bw2calc that are replaced now, as they were. Empty: bw2calc is as installed.
_saved: dict[tuple[str, str], Any] = {}


class _KeptFactors:
    """The factors an LCA object keeps from one solve to the next, with the settings and the
    matrix they were made from."""

    def __init__(self, matrix: sp.csc_matrix, settings: dict[str, Any]) -> None:
        self.factors = factorized(matrix, **settings)
        self.settings = settings
        self.indptr, self.indices = matrix.indptr.copy(), matrix.indices.copy()
        self.values = matrix.data.copy()

    def suit(self, matrix: sp.csc_matrix, settings: dict[str, Any]) -> bool:
        """Whether they are factors with these settings of a matrix of this pattern."""
        return (
            self.settings == settings
            and np.array_equal(self.indptr, matrix.indptr)
            and np.array_equal(self.indices, matrix.indices)
        )

    def refactor(self, matrix: sp.csc_matrix) -> None:
        self.factors.refactor(matrix)
        self.values = matrix.data.copy()


def enable(
    precision: str = "f64",
    threads: int = 1,
    monte_carlo_solver: str = "refactor",
    gmres_tolerance: float = 1e-15,
    single_demand: str = "auto",
    check: bool = True,
    check_tolerance: float = 1e-10,
    *,
    check_finite: bool = True,
) -> None:
    """Make bw2calc solve with fastlca, until ``disable()``.

    ``precision``: "f64" (default) or "mixed", of the factorizations. ``threads``: of the
    factorizations and solves, 1 (default), a count, or -1 for every core.
    ``monte_carlo_solver``: "refactor" (default) or "gmres", how ``next(lca)`` solves a
    draw; ``gmres_tolerance`` is the backward error GMRES reaches. ``single_demand``:
    "auto" (default) or "lu", how one demand vector is solved. ``check``,
    ``check_tolerance`` and ``check_finite`` go to every factorization and solve, as in
    ``fastlca.factorized``. The module docstring says more about each.

    A second call replaces the settings of the first. Raises ``RuntimeError``, and changes
    nothing, when bw2calc lacks a member the patch replaces (it is tested with bw2calc 4.2),
    and ``ValueError`` for an unknown ``single_demand`` or ``monte_carlo_solver``.
    """
    if single_demand not in ("auto", "lu"):
        raise ValueError("single_demand must be 'auto' or 'lu'")
    if monte_carlo_solver not in ("refactor", "gmres"):
        raise ValueError("monte_carlo_solver must be 'refactor' or 'gmres'")
    import bw2calc
    from bw2calc.fast_supply_arrays import demands_count

    # these are private members of bw2calc, and another version may lack them
    missing = [
        f"{where}.{name}"
        for where, name in _REPLACED
        if not hasattr(pkgutil.resolve_name(where), name)
    ]
    if missing:
        raise RuntimeError(
            f"fastlca_brightway is tested with bw2calc 4.2; bw2calc {bw2calc.__version__} "
            f"lacks {', '.join(missing)}"
        )
    if not _saved:
        for where, name in _REPLACED:
            _saved[where, name] = getattr(pkgutil.resolve_name(where), name)

    def lu_solver(
        matrix: Any,
        copy: bool = True,
        refine: bool = True,
        solver: str = "auto",
        transpose: bool = False,
    ) -> Callable[[Any], np.ndarray]:
        f = factorized(
            matrix,
            precision=precision,
            threads=threads,
            check=check,
            check_tolerance=check_tolerance,
            check_finite=check_finite,
        )
        return lambda b: f.solve(np.asarray(b, dtype=np.float64), transpose=transpose)

    def _calculate_factorized(self, demands, solver):
        # many demands at once (MultiLCA fast paths): one solve of many columns per chunk
        supply = np.zeros((self.technosphere_matrix.shape[0], demands_count(demands)))
        if not supply.shape[1]:
            return supply
        f = factorized(
            self.technosphere_matrix,
            precision=precision,
            threads=threads,
            check=check,
            check_tolerance=check_tolerance,
            check_finite=check_finite,
        )
        index = 0
        for chunk in self._demand_chunks(demands, self.chunk_size):
            k = chunk.shape[1]
            supply[:, index : index + k] = f.solve(np.asfortranarray(chunk, dtype=np.float64))
            index += k
        return supply

    def _spsolve(self, matrix, rhs, refine: bool = True):
        if sp.issparse(rhs):
            rhs = rhs.toarray()
        rhs = np.asarray(rhs, dtype=np.float64)
        m = matrix.tocsc()
        m.sort_indices()
        if monte_carlo_solver != "gmres" and rhs.ndim == 1 and single_demand == "auto":
            # one demand vector: GMRES without factorization when it converges fast;
            # LU (kept for later calls) when the same matrix comes back
            return _solve_once(
                m,
                rhs,
                precision=precision,
                threads=threads,
                check=check,
                check_tolerance=check_tolerance,
                check_finite=check_finite,
            )[0]
        gmres = monte_carlo_solver == "gmres"
        checks: dict[str, Any] = {
            "threads": threads,
            "check": check,
            "check_tolerance": check_tolerance,
            "check_finite": check_finite,
        }
        # gmres: single-precision factors are only a preconditioner; GMRES in f64 brings
        # every solve to backward error `gmres_tolerance` (GMRES-based iterative refinement)
        settings: dict[str, Any] = {"precision": "f32" if gmres else precision, **checks}
        # taken off `self` while they are in doubt: after a factorization that fails, a
        # singular draw, there are none to answer for another matrix
        kept = self.__dict__.pop("_fastlca_kept", None)
        if kept is None or not kept.suit(m, settings):
            kept = _KeptFactors(m, settings)
        if not gmres:
            if not np.array_equal(kept.values, m.data):
                kept.refactor(m)
            self._fastlca_kept = kept
            return kept.factors.solve(rhs)

        def one(b):
            x, _ = kept.factors.solve_perturbed(m, b, tolerance=gmres_tolerance)
            if x is None:
                # too far from the preconditioner: refactorize at this draw
                kept.refactor(m)
                x, _ = kept.factors.solve_perturbed(m, b, tolerance=gmres_tolerance)
                if x is None:
                    # single-precision factors are too weak for this draw: plain f64 LU
                    x = factorized(m, precision="f64", **checks).solve(b)
            return x

        if rhs.ndim == 1:
            x = one(rhs)
        else:
            x = np.column_stack([one(rhs[:, j]) for j in range(rhs.shape[1])])
        self._fastlca_kept = kept
        return x

    def decompose_technosphere(self) -> None:
        self.solver = factorized(
            self.technosphere_matrix,
            precision=precision,
            threads=threads,
            check=check,
            check_tolerance=check_tolerance,
            check_finite=check_finite,
        )

    def _direct_solver(self, pardiso=None):
        # anything but "pardiso", so bw2calc never takes its PARDISO-only branches;
        # callers that validate the name (IterativeLCA) get a stock non-PARDISO one,
        # and the `lu_solver` they then call is ours anyway
        if pardiso is None:
            return "fastlca"
        return _saved[_LCA_BASE, "_direct_solver"](self, pardiso=False)

    replacements = {
        "_spsolve": _spsolve,
        "decompose_technosphere": decompose_technosphere,
        "_direct_solver": _direct_solver,
        "_calculate_factorized": _calculate_factorized,
        "lu_solver": lu_solver,
    }
    for where, name in _REPLACED:
        setattr(pkgutil.resolve_name(where), name, replacements[name])


def disable() -> None:
    """Undo ``enable``: bw2calc solves with its own solvers again. Does nothing when
    bw2calc is not patched."""
    for (where, name), member in _saved.items():
        setattr(pkgutil.resolve_name(where), name, member)
    _saved.clear()


def _draw(lca: Any) -> None:
    """Advance ``lca`` to its next Monte Carlo draw of all matrices, without solving
    (the first half of ``bw2calc.LCA.__next__``)."""
    lca._delete_solver_state()
    for matrix in lca.matrix_labels:
        if hasattr(lca, matrix):
            next(getattr(lca, matrix))
    lca.snap_cancelled_technosphere_entries()
    if hasattr(lca, "after_matrix_iteration"):
        lca.after_matrix_iteration()


def monte_carlo(
    lca: Any, iterations: int, batch_size: int = 32, gmres_tolerance: float = 1e-15
) -> np.ndarray:
    """The characterized scores of ``iterations`` Monte Carlo draws of ``lca``, one per draw.

    ``lca`` is an ``LCA`` built with ``use_distributions=True``, after ``lci()`` and
    ``lcia()``. The draws are those ``next(lca)`` would make, and the first score is that of
    a new draw, not of the values ``lca`` holds. ``batch_size`` draws are solved at a time by
    GMRES, with single-precision factors of the first draw as the preconditioner, to the
    backward error ``gmres_tolerance``. The settings of ``enable`` don't apply here.

    Raises ``ValueError`` where the scores would not be those of ``next(lca)``: after
    ``normalize()`` or ``weight()``, and after ``keep_first_iteration()`` until the kept
    iteration is used. ``next(lca)`` with ``enable()`` answers these.
    """
    if not hasattr(lca, "characterized_inventory"):
        raise ValueError("monte_carlo needs an LCA of one demand, after lci() and lcia()")
    # `lca.score` takes the weighted inventory first, then the normalized one
    if hasattr(lca, "weighted_inventory") or hasattr(lca, "normalized_inventory"):
        raise ValueError(
            "monte_carlo gives characterized scores, and this LCA is normalized or weighted: "
            "call enable() and use next(lca) and lca.score"
        )
    if getattr(lca, "keep_first_iteration_flag", False):
        raise ValueError(
            "monte_carlo starts with a new draw, and keep_first_iteration() asks for the current "
            "one: call enable() and use next(lca) and lca.score"
        )
    scores = []
    f = None
    demand = lca.demand_array
    while len(scores) < iterations:
        mats, bios, chars = [], [], []
        for _ in range(min(batch_size, iterations - len(scores))):
            _draw(lca)
            m = lca.technosphere_matrix.tocsc()
            m.sort_indices()
            mats.append(m)
            bios.append(lca.biosphere_matrix.copy())
            chars.append(lca.characterization_matrix.copy())
        if f is None:
            f = factorized(mats[0], precision="f32")
        X, ok, _ = f.solve_perturbed_batch(mats, demand, tolerance=gmres_tolerance)
        for d, m in enumerate(mats):
            x: np.ndarray | None = X[:, d]
            if not ok[d]:
                # far from the preconditioner: factorize this draw and refine
                g = factorized(m, precision="f32")
                x, _ = g.solve_perturbed(m, demand, tolerance=gmres_tolerance)
                if x is None:
                    x = factorized(m, precision="f64").solve(demand)
            scores.append(float((chars[d] @ (bios[d] @ x)).sum()))
    return np.array(scores)
