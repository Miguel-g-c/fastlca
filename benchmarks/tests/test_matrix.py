import json
import subprocess

import click
import numpy as np
import pytest
import scipy.sparse as sp

from fastlca_benchmarks.matrix import (
    Exchanges,
    Matrices,
    check,
    read_csc,
    same_bits,
    sum_exchanges,
    write_csc,
)


def csc(data, indices, indptr, shape=(2, 2)) -> sp.csc_matrix:
    return sp.csc_matrix((np.array(data, float), indices, indptr), shape=shape)


GOOD = csc([1, -0.5, 1], [0, 0, 1], [0, 1, 3])


def exchanges(amount: float, sigma: float = 0.1) -> Exchanges:
    """Those of GOOD, when `amount` is 0.25: its input is the sum of two."""
    return Exchanges(
        row=np.array([0, 0, 0, 1]),
        col=np.array([0, 1, 1, 1]),
        amount=np.array([1, -0.25, -amount, 1]),
        sigma=np.array([0, sigma, 0, 0]),
    )


def test_good_matrices_pass():
    b = csc([0.0, 2.0], [0, 1], [0, 2, 2])  # a stored zero and an empty column
    c = sp.csr_matrix(np.array([[1.0, 0.0]]))
    check(Matrices(GOOD, b, c, exchanges(0.25)))


@pytest.mark.parametrize(
    ("matrices", "message"),
    [
        (Matrices(csc([1, 1], [0, 1], [0, 1, 2], (3, 2))), "not square"),
        (Matrices(csc([1, np.nan], [0, 1], [0, 1, 2])), "A is not finite at entry 1"),
        (Matrices(csc([1, 1, 1], [0, 1, 0], [0, 1, 3])), "not sorted, or holds an entry twice"),
        (Matrices(csc([1, 1, 1], [0, 1, 1], [0, 1, 3])), "not sorted, or holds an entry twice"),
        (Matrices(csc([1, 0, 1], [0, 0, 1], [0, 1, 3])), "A stores a zero at entry 1"),
        (Matrices(csc([1, 1], [0, 1], [0, 2, 2])), "A has no entry in column 1"),
        (Matrices(csc([1, 1], [0, 0], [0, 1, 2])), "A has no entry in row 1"),
        (Matrices(GOOD, csc([1], [0], [0, 1], (4, 1))), "B has 1 columns and A 2"),
        (Matrices(GOOD, csc([np.inf], [0], [0, 1, 1], (4, 2))), "B is not finite"),
        (Matrices(GOOD, characterization=sp.csr_matrix((1, 4))), "C without B"),
        (Matrices(GOOD, sp.csc_matrix((4, 2)), sp.csr_matrix((1, 3))), "not the rows of B"),
        (Matrices(GOOD, exchanges=exchanges(0.3)), "do not sum to A"),
        (Matrices(GOOD, exchanges=exchanges(0.25, sigma=-1)), "sigma is negative"),
    ],
)
def test_the_contract_refuses_a_bad_matrix(matrices, message):
    with pytest.raises(click.ClickException, match=message):
        check(matrices)


def test_exchanges_of_one_entry_are_summed():
    a = sum_exchanges([1.0, 2.0, -3.0, 3.0], [0, 0, 1, 1], [0, 0, 1, 1], (2, 2))
    assert (a.nnz, a[0, 0]) == (1, 3.0)
    kept = sum_exchanges([1.0, 2.0, -3.0, 3.0], [0, 0, 1, 1], [0, 0, 1, 1], (2, 2), keep_zeros=True)
    assert kept.nnz == 2


def test_the_benchmark_program_reads_what_is_written(tmp_path, program):
    path = tmp_path / "good.csc"
    write_csc(GOOD, path)
    assert same_bits(read_csc(path), GOOD)
    out = subprocess.run([program, "stats", "--matrix", path], capture_output=True, check=True)
    assert json.loads(out.stdout) | {"n": 2, "nnz": 3, "max_row_nnz": 2} == json.loads(out.stdout)
