"""What the module raises for input it cannot solve, and what its settings change. Needs numpy, scipy and pytest only:

.venv/bin/python -m pytest tests/test_errors.py
"""

import contextlib
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg  # noqa: F401

import fastlca


@contextlib.contextmanager
def value_error(match):
    """A ValueError that is not a LinAlgError (numpy's LinAlgError is a ValueError)."""
    with pytest.raises(ValueError, match=match) as caught:
        yield
    assert type(caught.value) is ValueError, type(caught.value)


def good(n=40):
    """A diagonally dominant matrix with three diagonals."""
    return sp.diags(
        [np.full(n - 1, -0.3), np.ones(n), np.full(n - 1, -0.2)], [-1, 0, 1], format="csc"
    )


# A cycle of 300 products whose diagonal (1e-7) is too weak for diagonal pivots: the
# factors alone give wrong numbers and no error, the check gives the solution.
# (`weak_block` of crates/solver/tests/common/mod.rs.)
WEAK = """
import numpy as np, scipy.sparse as sp

def weak(n=300):
    mask = (1 << 64) - 1
    state = 0x9E3779B97F4A7C15
    def rnd():
        nonlocal state
        state ^= (state << 13) & mask
        state ^= state >> 7
        state ^= (state << 17) & mask
        return state
    e = {}
    for j in range(n):
        for _ in range(6):
            i = rnd() % n
            e[(j, i)] = (rnd() % 1_000_000) / 1e6 + 1e-3
        e[(j, (j + 1) % n)] = 1.0
    for j in range(n):
        e[(j, j)] = 1e-7
    cols, rows = zip(*e.keys())
    return sp.csc_matrix((list(e.values()), (rows, cols)), shape=(n, n))

def error(**kw):
    import fastlca
    w = weak()
    exact = 1.0 + (np.arange(w.shape[0]) % 3)
    x = fastlca.factorized(w, **kw).solve(w @ exact)
    return float(np.abs(x - exact).max())
"""


def test_a_singular_matrix_raises_linalgerror():
    # rows 0 and 1 are opposite; a column without entries
    dependent = sp.csc_matrix(np.array([[1.0, -1.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    empty_column = sp.csc_matrix(
        (np.array([1.0, 1.0]), (np.array([0, 1]), np.array([0, 0]))), shape=(3, 3)
    )
    for a in (dependent, empty_column):
        for check in (True, False):
            with pytest.raises(np.linalg.LinAlgError, match="singular"):
                fastlca.factorized(a, check=check)
        # the first call, which tries without a factorization, and the second
        for _ in range(2):
            with pytest.raises(np.linalg.LinAlgError, match="singular"):
                fastlca.solve(a, np.ones(3))


def test_a_non_finite_right_hand_side_raises_valueerror_with_its_column():
    a = good()
    n = a.shape[0]
    f = fastlca.factorized(a)
    b = np.ones(n)
    b[3] = np.nan
    with value_error(r"right-hand side \(column 0\)$"):
        f.solve(b)
    with value_error(r"right-hand side \(column 0\)$"):
        fastlca.solve(a, b)
    columns = np.ones((n, 3))
    columns[5, 1] = np.inf
    for transpose in (False, True):
        with value_error(r"right-hand side \(column 1\)$"):
            f.solve(columns, transpose=transpose)
    # the factorization is as it was
    x = f.solve(np.ones(n))
    assert np.abs(a @ x - 1.0).max() < 1e-12


def test_a_non_finite_matrix_raises_valueerror():
    a = good()
    n = a.shape[0]
    broken = a.copy()
    broken.data[7] = np.nan
    with value_error("non-finite entry in the matrix"):
        fastlca.factorized(broken)
    with value_error("non-finite entry in the matrix"):
        fastlca.solve(broken, np.ones(n))
    # a refactorization that fails leaves nothing to solve with, until one succeeds
    f = fastlca.factorized(a)
    with value_error("non-finite entry in the matrix"):
        f.refactor(broken)
    with value_error("non-finite entry in the matrix"):
        f.solve(np.ones(n))
    f.refactor(a)
    x = f.solve(np.ones(n))
    assert np.abs(a @ x - 1.0).max() < 1e-12


def test_refactor_with_another_pattern_is_refused_and_keeps_the_factors():
    a = good()
    n = a.shape[0]
    f = fastlca.factorized(a)
    other = sp.diags([np.ones(n), np.full(n - 2, -0.2)], [0, 2], format="csc")
    with value_error("same sparsity pattern"):
        f.refactor(other)
    x = f.solve(np.ones(n))
    assert np.abs(a @ x - 1.0).max() < 1e-12


@pytest.mark.parametrize("tolerance", [np.nan, np.inf, -1.0])
def test_a_check_tolerance_that_is_no_tolerance_raises_valueerror(tolerance):
    a = good()
    with value_error("check_tolerance"):
        fastlca.factorized(a, check_tolerance=tolerance)
    with value_error("check_tolerance"):
        fastlca.solve(a, np.ones(a.shape[0]), check_tolerance=tolerance)


def test_a_subnormal_demand_solves_on_perturbed_matrices():
    """A demand below the normal range (largest value under 2.2e-308) through the solves
    preconditioned by the factors of a nearby matrix, which scale the demand to about 1
    first: a solution, not None."""
    a = good()
    n = a.shape[0]
    f = fastlca.factorized(a)
    draws = []
    for d in range(2):
        m = a.copy()
        m.data = m.data * (1.0 + 0.01 * np.cos(np.arange(m.nnz) + d))
        draws.append(m)
    unit = np.zeros(n)
    unit[n // 3] = 1.0
    for top in (1e-310, 5e-324):
        b = top * unit
        assert 0.0 < b.max() < np.finfo(float).tiny
        # the solution for a demand of 1, scaled: independent of how the demand is scaled
        exact = [top * sp.linalg.spsolve(m, unit) for m in draws]
        close = 4 * 5e-324 + 1e-9 * top
        x, solves = f.solve_perturbed(draws[0], b)
        assert x is not None, f"largest value {top}: no solution after {solves} solves"
        assert np.abs(x - exact[0]).max() <= close
        xs, converged, _ = f.solve_perturbed_batch(draws, b)
        assert converged == [True, True], f"largest value {top}"
        for d in range(2):
            assert np.abs(xs[:, d] - exact[d]).max() <= close


@pytest.mark.parametrize("threads", [0, -2, -100])
def test_threads_zero_or_below_minus_one_raises_valueerror_naming_minus_one(threads):
    a = good()
    b = np.ones(a.shape[0])
    one = np.array([0], dtype=np.int64)
    with value_error("-1 for every core"):
        fastlca.factorized(a, threads=threads)
    with value_error("-1 for every core"):
        fastlca.solve(a, b, threads=threads)
    with value_error("-1 for every core"):
        fastlca.monte_carlo(a, one, one, np.array([0.1]), b, b, 4, threads=threads)


def test_monte_carlo_entries_of_unequal_lengths_raise_valueerror():
    """The binding checks the lengths before the Rust side would panic on them."""
    a = good()
    b = np.ones(a.shape[0])
    one, two = np.array([0], dtype=np.int64), np.array([0, 1], dtype=np.int64)
    for rows, cols, scale in [
        (one, one, np.array([0.1, 0.1])),
        (two, two, np.array([0.1])),
        (two, one, np.array([0.1])),
    ]:
        with value_error("inconsistent lengths"):
            fastlca.monte_carlo(a, rows, cols, scale, b, b, 4)


def test_monte_carlo_counts_the_draws_that_fail_and_says_why():
    b = np.ones(2)
    entries = np.array([], dtype=np.int64)
    scale = np.array([])
    singular = sp.csc_matrix(np.ones((2, 2)))
    no_solution = np.array([1.0, 0.0])
    scores, info = fastlca.monte_carlo(singular, entries, entries, scale, no_solution, b, 10)
    failed_draws, first_error = info[3:]
    assert np.isnan(scores).all() and failed_draws == 10
    assert first_error is not None and "singular" in first_error
    sound = sp.csc_matrix(np.eye(2))
    scores, info = fastlca.monte_carlo(sound, entries, entries, scale, b, b, 10)
    assert np.array_equal(scores, np.full(10, 2.0)) and info[3:] == (0, None)


def test_threads_minus_one_is_every_core_and_gives_the_answer_of_one():
    a = good()
    b = np.arange(1.0, a.shape[0] + 1.0)
    one = np.array([0], dtype=np.int64)
    exact = sp.linalg.spsolve(a, b)
    for threads in (1, -1, 3):
        assert np.abs(fastlca.factorized(a, threads=threads)(b) - exact).max() < 1e-12
        x, _ = fastlca.solve(a, b, threads=threads)
        assert np.abs(x - exact).max() < 1e-12
    scores = [
        fastlca.monte_carlo(a, one, one, np.array([0.1]), b, b, 20, seed=3, threads=t)[0]
        for t in (1, -1)
    ]
    assert np.array_equal(scores[0], scores[1])


SOLVED_THREE_TIMES = """
import fastlca
n = 40
a = sp.diags([np.full(n - 1, -0.3), np.ones(n), np.full(n - 1, -0.2)], [-1, 0, 1], format="csc")
b = np.ones(n)
for _ in range(3):
    x, how = fastlca.solve(a, b)
    assert np.abs(a @ x - b).max() < 1e-12
    print(how)
"""


def in_a_new_process(script):
    """What `script` prints in a new process, where the module holds nothing yet."""
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    return out.stdout.split()


def test_the_check_is_on_by_default_and_gives_the_solution_of_a_weak_matrix():
    script = WEAK + "print(error(), error(check=True), error(check=False))"
    default, on, off = [float(v) for v in in_a_new_process(script)]
    assert default == on < 1e-8
    assert off > 1e-3


def test_the_check_accepts_what_its_tolerance_allows():
    # a tolerance of 1 accepts the wrong numbers of the weak matrix
    script = WEAK + "print(error(check_tolerance=1.0), error(check_tolerance=1e-10), error())"
    loose, tight, default = [float(v) for v in in_a_new_process(script)]
    assert loose > 1e-3
    assert default == tight < 1e-8


def test_solve_factorizes_a_matrix_the_second_time_and_keeps_its_factors():
    how = in_a_new_process("import numpy as np, scipy.sparse as sp" + SOLVED_THREE_TIMES)
    assert how == ["gmres", "new_factorization", "kept_factors"]


def test_solve_of_a_zero_right_hand_side_says_so():
    a = sp.diags([np.full(39, -0.3), np.ones(40), np.full(39, -0.2)], [-1, 0, 1], format="csc")
    x, how = fastlca.solve(a, np.zeros(40))
    assert how == "zero_rhs" and not x.any()


def test_solve_of_a_demand_that_reaches_no_loop_says_substitution():
    # processes 0 and 1 buy from each other (a loop); 2 buys from 3, and neither is tied to
    # the loop: a demand of 2 is answered by substitution alone, exactly, one of 0 by GMRES
    rows = [0, 1, 0, 1, 2, 3, 3]
    cols = [0, 0, 1, 1, 2, 2, 3]
    vals = [1.0, -0.5, -0.5, 1.0, 2.0, -0.5, 1.0]
    a = sp.csc_matrix((vals, (rows, cols)), shape=(4, 4))
    fastlca.clear_caches()
    x, how = fastlca.solve(a, np.array([0.0, 0.0, 1.0, 0.0]), precision="f64")
    assert how == "substitution" and list(x) == [0.0, 0.0, 0.5, 0.25]
    fastlca.clear_caches()
    x, how = fastlca.solve(a, np.array([1.0, 0.0, 0.0, 0.0]), precision="f64")
    assert how == "gmres" and np.abs(a @ x - [1.0, 0.0, 0.0, 0.0]).max() < 1e-14


def test_solve_of_a_matrix_without_loops_says_substitution():
    # a supply chain without loops: each process takes 1.2 units of the one before
    n = 40
    a = sp.diags([np.full(n - 1, -1.2), np.ones(n)], [-1, 0], format="csc")
    b = np.ones(n)
    fastlca.clear_caches()
    x, how = fastlca.solve(a, b, precision="f64")
    assert how == "substitution" and np.abs(a @ x - b).max() <= 1e-12 * np.abs(x).max()


def test_solve_factorizes_a_declined_matrix_though_factors_of_its_pattern_are_kept():
    # rows 0 and 5 swapped: column 0 has no diagonal entry, so GMRES declines and the
    # first matrix is factorized; a second one with the same pattern is factorized too
    script = """
import numpy as np, scipy.sparse as sp, fastlca
n = 40
t = sp.diags([np.full(n - 1, -0.3), np.ones(n), np.full(n - 1, -0.2)], [-1, 0, 1], format="csr")
order = np.arange(n)
order[[0, 5]] = [5, 0]
a = sp.csc_matrix(t[order])
b = np.ones(n)
for m in (a, a * 1.01):
    x, how = fastlca.solve(m, b)
    assert np.abs(m @ x - b).max() < 1e-12
    print(how)
"""
    assert in_a_new_process(script) == ["new_factorization", "new_factorization"]
