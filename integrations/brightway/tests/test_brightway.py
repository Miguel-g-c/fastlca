"""bw2calc gives the same numbers with fastlca and with its own solver, on a synthetic
technosphere built here (in-memory bw_processing datapackages, fixed seeds)."""

import pkgutil
import warnings
from typing import Any

import bw2calc as bc
import bw_processing as bwp
import numpy as np
import pytest
import scipy.sparse as sp
from bw2calc.calculation_config import CalculationConfig

import fastlca_brightway

# fastlca against stock bw2calc (SuperLU), as the largest difference relative to the
# largest value: rounding, with room for the draws far from the first (FAR).
TOLERANCE = 1e-12

N = 300  # products
FIRST_ID = 1000  # bw2calc ids of the products: FIRST_ID .. FIRST_ID + N - 1
FLOWS = 20  # elementary flows

# bw2calc solves with SuperLU here, also where a solver that it prefers is installed: TOLERANCE is
# measured against it, and KLU is less accurate
SUPERLU = CalculationConfig(direct_solver="superlu")
SUPERLU_DRAWS = CalculationConfig(direct_solver="superlu", use_distributions=True, seed=7)


@pytest.fixture(autouse=True)
def quiet():
    # bw2calc warns about its own defaults (solver, direction); not what is tested here
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


@pytest.fixture
def enable():
    """`fastlca_brightway.enable`, undone after the test."""
    yield fastlca_brightway.enable
    fastlca_brightway.disable()


def technosphere(seed=42):
    """A productive technosphere shaped like a process database: 1 on the diagonal, about
    five inputs per process that add up to 0.3 to 0.9 of its output."""
    rng = np.random.default_rng(seed)
    cols = np.repeat(np.arange(N), 5)
    rows = rng.integers(0, N, cols.size)
    keep = rows != cols
    inputs = sp.csc_matrix((rng.random(keep.sum()), (rows[keep], cols[keep])), shape=(N, N))
    share = rng.uniform(0.3, 0.9, N) / np.maximum(np.asarray(inputs.sum(axis=0)).ravel(), 1e-300)
    return (sp.identity(N, format="csc") - inputs @ sp.diags(share)).tocsc()


def datapackage(sigma=None, methods=0, seed=0, normalization=None, weighting=None):
    """Technosphere, biosphere and `methods` characterizations. With `sigma`, the inputs
    of the technosphere are lognormal with that scale (median: their value). `normalization`:
    the factor of every flow; `weighting`: the one factor of the method."""
    rng = np.random.default_rng(seed)
    a = technosphere().tocoo()
    dp = bwp.create_datapackage()
    t = np.zeros(a.nnz, dtype=bwp.INDICES_DTYPE)
    t["row"], t["col"] = a.row + FIRST_ID, a.col + FIRST_ID
    extra: dict[str, Any] = {}
    if sigma is not None:
        unc = np.zeros(a.nnz, dtype=bwp.UNCERTAINTY_DTYPE)
        off = a.row != a.col
        unc["uncertainty_type"] = np.where(off, 2, 0)
        unc["loc"] = np.where(off, np.log(np.abs(a.data)), a.data)
        unc["scale"] = np.where(off, sigma, np.nan)
        unc["negative"] = a.data < 0
        unc["shape"] = unc["minimum"] = unc["maximum"] = np.nan
        extra["distributions_array"] = unc
    dp.add_persistent_vector(
        matrix="technosphere_matrix",
        name="t",
        indices_array=t,
        data_array=a.data,
        flip_array=np.zeros(a.nnz, dtype=bool),
        **extra,
    )
    nb = 3 * N
    b = np.zeros(nb, dtype=bwp.INDICES_DTYPE)
    b["row"], b["col"] = rng.integers(1, FLOWS + 1, nb), rng.integers(0, N, nb) + FIRST_ID
    dp.add_persistent_vector(
        matrix="biosphere_matrix",
        name="b",
        indices_array=b,
        data_array=rng.random(nb),
        flip_array=np.zeros(nb, dtype=bool),
    )
    for k in range(methods):
        c = np.zeros(FLOWS, dtype=bwp.INDICES_DTYPE)
        c["row"], c["col"] = np.arange(1, FLOWS + 1), 0
        dp.add_persistent_vector(
            matrix="characterization_matrix",
            name=f"c{k}",
            identifier=[f"m{k}"],
            indices_array=c,
            data_array=rng.random(FLOWS),
            flip_array=np.zeros(FLOWS, dtype=bool),
            global_index=0,
        )
    if normalization is not None:
        flows = np.zeros(FLOWS, dtype=bwp.INDICES_DTYPE)
        flows["row"] = flows["col"] = np.arange(1, FLOWS + 1)
        dp.add_persistent_vector(
            matrix="normalization_matrix",
            name="n",
            indices_array=flows,
            data_array=np.full(FLOWS, normalization),
        )
    if weighting is not None:
        dp.add_persistent_vector(
            matrix="weighting_matrix",
            name="w",
            indices_array=np.zeros(1, dtype=bwp.INDICES_DTYPE),
            data_array=np.array([weighting]),
        )
    return dp


def assert_close(ours, stock):
    ours, stock = np.asarray(ours), np.asarray(stock)
    assert ours.shape == stock.shape
    assert np.abs(ours - stock).max() <= TOLERANCE * np.abs(stock).max()


def lci_supplies(config=SUPERLU):
    """Supply arrays of lci(), of lci_calculation() on new values, and of redo_lci() with
    a kept factorization for three more functional units."""
    lca = bc.LCA({FIRST_ID + N // 2: 1.0}, data_objs=[datapackage()], calculation_config=config)
    lca.lci()
    out = [np.array(lca.supply_array)]
    lca.technosphere_matrix = lca.technosphere_matrix * (1 + 1e-3)
    lca.lci_calculation()
    out.append(np.array(lca.supply_array))
    lca.decompose_technosphere()
    for j in range(3):
        lca.redo_lci({FIRST_ID + 7 * j: 1.0})
        out.append(np.array(lca.supply_array))
    return np.array(out)


@pytest.mark.parametrize("single_demand", ["auto", "lu"])
def test_lci_gives_the_supply_of_bw2calc(enable, single_demand):
    stock = lci_supplies()
    enable(single_demand=single_demand)
    assert_close(lci_supplies(), stock)


# the scale of the lognormal inputs at which every draw is too far from the factors of the
# first one: GMRES gives up and the draw is factorized again
FAR = 2.0


def monte_carlo_supplies(draws=10, sigma=0.1):
    lca = bc.LCA(
        {FIRST_ID + N // 2: 1.0},
        data_objs=[datapackage(sigma=sigma)],
        calculation_config=SUPERLU_DRAWS,
    )
    lca.lci()
    out = [np.array(lca.supply_array)]
    for _ in range(draws):
        next(lca)
        out.append(np.array(lca.supply_array))
    return np.array(out)


@pytest.mark.parametrize(
    "monte_carlo_solver, single_demand",
    [("refactor", "auto"), ("refactor", "lu"), ("gmres", "auto")],
)
def test_monte_carlo_draws_give_the_supply_of_bw2calc(enable, monte_carlo_solver, single_demand):
    stock = monte_carlo_supplies()
    enable(monte_carlo_solver=monte_carlo_solver, single_demand=single_demand)
    assert_close(monte_carlo_supplies(), stock)


def test_gmres_monte_carlo_refactorizes_far_draws_and_gives_the_supply_of_bw2calc(
    enable, monkeypatch
):
    refactored = []

    class Counting:
        def __init__(self, factors):
            self.factors = factors

        def refactor(self, matrix):
            refactored.append(1)
            self.factors.refactor(matrix)

        def __getattr__(self, name):
            return getattr(self.factors, name)

    factorized = fastlca_brightway.factorized
    monkeypatch.setattr(
        fastlca_brightway, "factorized", lambda *a, **k: Counting(factorized(*a, **k))
    )
    stock = monte_carlo_supplies(sigma=FAR)
    enable(monte_carlo_solver="gmres")
    assert_close(monte_carlo_supplies(sigma=FAR), stock)
    assert refactored, "no draw was refactorized"


def batched_scores(sigma, draws=40):
    """The scores of fastlca_brightway.monte_carlo and of bw2calc's own loop."""

    def lca():
        m = bc.LCA(
            {FIRST_ID + N // 2: 1.0},
            data_objs=[datapackage(sigma=sigma, methods=1)],
            calculation_config=SUPERLU_DRAWS,
        )
        m.lci()
        m.lcia()
        return m

    stock = lca()
    loop = []
    for _ in range(draws):
        next(stock)
        loop.append(stock.score)
    return fastlca_brightway.monte_carlo(lca(), draws, batch_size=16), loop


def test_batched_monte_carlo_gives_the_scores_of_the_bw2calc_loop():
    assert_close(*batched_scores(sigma=0.1))


def test_batched_monte_carlo_factorizes_far_draws_and_gives_the_scores_of_the_loop(monkeypatch):
    made = []
    factorized = fastlca_brightway.factorized
    monkeypatch.setattr(
        fastlca_brightway, "factorized", lambda *a, **k: made.append(1) or factorized(*a, **k)
    )
    assert_close(*batched_scores(sigma=FAR))
    assert len(made) > 1, "no draw was factorized on its own"


def an_lca_after_lcia(**matrices):
    """An LCA with uncertain inputs, after `lci()` and `lcia()`."""
    lca = bc.LCA(
        {FIRST_ID + N // 2: 1.0},
        data_objs=[datapackage(sigma=0.1, methods=1, **matrices)],
        calculation_config=SUPERLU_DRAWS,
    )
    lca.lci()
    lca.lcia()
    return lca


@pytest.mark.parametrize("steps", [["normalize"], ["weight"], ["normalize", "weight"]])
def test_batched_monte_carlo_refuses_a_normalized_or_weighted_score(steps):
    """`lca.score` is then no longer the characterized one, which is all the batches give."""
    lca = an_lca_after_lcia(normalization=3.0, weighting=2.0)
    characterized = lca.score
    for step in steps:
        getattr(lca, step)()
    assert lca.score != pytest.approx(characterized)
    with pytest.raises(ValueError, match=r"next\(lca\)"):
        fastlca_brightway.monte_carlo(lca, 2)


def test_batched_monte_carlo_refuses_to_skip_the_first_iteration_the_caller_keeps():
    lca = an_lca_after_lcia()
    lca.keep_first_iteration()
    with pytest.raises(ValueError, match=r"next\(lca\)"):
        fastlca_brightway.monte_carlo(lca, 2)
    next(lca)  # uses the kept iteration up
    assert len(fastlca_brightway.monte_carlo(lca, 2)) == 2


def test_batched_monte_carlo_refuses_an_lca_without_an_impact_assessment():
    lca = bc.LCA({FIRST_ID: 1.0}, data_objs=[datapackage(sigma=0.1, methods=1)])
    lca.lci()
    with pytest.raises(ValueError, match=r"lcia\(\)"):
        fastlca_brightway.monte_carlo(lca, 2)


DEMANDS = {f"fu{d}": {FIRST_ID + 11 * d: 1.0} for d in range(12)}
METHODS = 4
CONFIG = {"impact_categories": [(f"m{k}",) for k in range(METHODS)]}


def multi_scores(config=SUPERLU):
    m = bc.MultiLCA(DEMANDS, CONFIG, [datapackage(methods=METHODS)], calculation_config=config)
    m.lci()
    m.lcia()
    return [m.scores[(f"m{k}",), fu] for k in range(METHODS) for fu in DEMANDS]


def test_multilca_gives_the_scores_of_bw2calc(enable):
    stock = multi_scores()
    enable()
    assert_close(multi_scores(), stock)


def fast_scores(direction, config=SUPERLU):
    # bw2calc runs FastScoresOnlyMultiLCA with its default configuration only with PARDISO,
    # UMFPACK or KLU installed, patched or not; with SuperLU chosen explicitly it always runs
    m = bc.FastScoresOnlyMultiLCA(
        DEMANDS,
        CONFIG,
        [datapackage(methods=METHODS)],
        direction=direction,
        calculation_config=config,
    )
    return np.asarray(m.calculate().values).ravel()


@pytest.mark.parametrize("direction", ["forward", "adjoint"])
def test_fast_scores_give_the_scores_of_bw2calc(enable, monkeypatch, direction):
    stock = fast_scores(direction)
    made = []
    factorized = fastlca_brightway.factorized
    monkeypatch.setattr(
        fastlca_brightway, "factorized", lambda *a, **k: made.append(1) or factorized(*a, **k)
    )
    enable()
    assert_close(fast_scores(direction), stock)
    assert made, "fastlca made no factorization"


INSTALLED = {"pardiso": bc.PYPARDISO, "umfpack": bc.UMFPACK, "klu": bc.KLU, "superlu": True}


@pytest.mark.parametrize("solver", [name for name, installed in INSTALLED.items() if installed])
@pytest.mark.parametrize(
    "results",
    [
        lci_supplies,
        multi_scores,
        lambda config=SUPERLU: fast_scores("forward", config),
        lambda config=SUPERLU: fast_scores("adjoint", config),
    ],
    ids=["LCA", "MultiLCA", "FastScoresOnlyMultiLCA-forward", "FastScoresOnlyMultiLCA-adjoint"],
)
def test_enable_solves_with_fastlca_whichever_solver_bw2calc_is_told_to_use(
    enable, monkeypatch, solver, results
):
    stock = results()
    calls = []
    for name in ("factorized", "_solve_once"):
        original = getattr(fastlca_brightway, name)

        def counted(*args, original=original, **options):
            calls.append(1)
            return original(*args, **options)

        monkeypatch.setattr(fastlca_brightway, name, counted)
    enable()
    assert_close(results(CalculationConfig(direct_solver=solver)), stock)
    assert calls, "fastlca solved nothing"


def test_a_second_enable_is_not_answered_with_the_factors_of_the_first(enable, monkeypatch):
    """The factors stay on the LCA object. Those of the first settings here are in single
    precision and never checked."""
    made = []
    factorized = fastlca_brightway.factorized

    def recording(matrix, precision="f64", **options):
        made.append((precision, options["check"]))
        return factorized(matrix, precision=precision, **options)

    monkeypatch.setattr(fastlca_brightway, "factorized", recording)
    enable(monte_carlo_solver="gmres")
    lca = bc.LCA({FIRST_ID + N // 2: 1.0}, data_objs=[datapackage()])
    lca.lci()
    enable(single_demand="lu")
    lca.lci_calculation()
    enable(single_demand="lu", check=False)
    lca.lci_calculation()
    lca.lci_calculation()
    assert made == [("f32", True), ("f64", True), ("f64", False)]


def test_a_singular_matrix_does_not_spoil_the_one_before(enable):
    enable(single_demand="lu")
    lca = bc.LCA({FIRST_ID + N // 2: 1.0}, data_objs=[datapackage()])
    lca.lci()
    good, supply = lca.technosphere_matrix.copy(), np.array(lca.supply_array)
    lca.technosphere_matrix = good.copy()
    lca.technosphere_matrix.data[:] = 0.0
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        lca.lci_calculation()
    lca.technosphere_matrix = good
    lca.lci_calculation()
    assert_close(lca.supply_array, supply)


def test_the_f64_fallback_of_gmres_monte_carlo_keeps_the_check_settings(enable, monkeypatch):
    """With monte_carlo_solver="gmres" a draw that single-precision factors cannot
    precondition is solved by an f64 factorization. It must get the caller's `check`,
    `check_tolerance` and `check_finite`, as every other factorization of the patch does.
    The weak factors are made here: no small matrix defeats them."""

    class NoPreconditioner:
        def __init__(self, factors):
            self.factors = factors

        def solve_perturbed(self, matrix, b, tolerance=1e-12, max_preconditioner_solves=200):
            return None, max_preconditioner_solves + 1

        def refactor(self, matrix):
            self.factors.refactor(matrix)

    made = []
    factorized = fastlca_brightway.factorized

    def recording(matrix, precision="f64", **options):
        made.append((precision, options))
        f = factorized(matrix, precision=precision, **options)
        return NoPreconditioner(f) if precision == "f32" else f

    monkeypatch.setattr(fastlca_brightway, "factorized", recording)
    stock = monte_carlo_supplies(draws=2)
    settings = {"check": False, "check_tolerance": 1e-13, "check_finite": False}
    enable(monte_carlo_solver="gmres", **settings)
    assert_close(monte_carlo_supplies(draws=2), stock)
    assert "f64" in [precision for precision, _ in made], "the fallback was not reached"
    for precision, options in made:
        assert {k: options.get(k) for k in settings} == settings, f"precision {precision}"


# what `enable` replaces: (where, the name there)
LCA_BASE = "bw2calc.lca_base.LCABase"
MIXIN = "bw2calc.fast_supply_arrays.FastSupplyArraysMixin"
REPLACED = [
    (LCA_BASE, "_spsolve"),
    (LCA_BASE, "decompose_technosphere"),
    (LCA_BASE, "_direct_solver"),
    (MIXIN, "_calculate_factorized"),
    ("bw2calc.utils", "lu_solver"),
    ("bw2calc.lca_base", "lu_solver"),
    ("bw2calc.fast_scores", "lu_solver"),
    ("bw2calc.fast_supply_arrays", "lu_solver"),
    ("bw2calc.iterative_lca", "lu_solver"),
]


def members_of_bw2calc():
    return {
        (where, name): getattr(pkgutil.resolve_name(where), name, None) for where, name in REPLACED
    }


@pytest.mark.parametrize("where, name", REPLACED)
def test_enable_changes_nothing_when_bw2calc_lacks_a_member(enable, monkeypatch, where, name):
    monkeypatch.delattr(f"{where}.{name}")
    before = members_of_bw2calc()
    with pytest.raises(RuntimeError, match=name):
        enable()
    assert members_of_bw2calc() == before


def test_disable_after_two_calls_of_enable_gives_bw2calc_back_as_it_was():
    before = members_of_bw2calc()
    fastlca_brightway.enable()
    fastlca_brightway.enable(single_demand="lu")
    assert not [key for key, member in members_of_bw2calc().items() if member is before[key]]
    fastlca_brightway.disable()
    assert members_of_bw2calc() == before


def test_every_public_function_has_a_docstring():
    names = fastlca_brightway.__all__
    assert not [name for name in names if not getattr(fastlca_brightway, name).__doc__]
