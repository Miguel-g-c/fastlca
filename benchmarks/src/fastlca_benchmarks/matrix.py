"""The matrices of a dataset: how they are made from exchanges, what every dataset has to
satisfy, and the files they are kept in.

No message holds a value of a matrix, only positions and counts: many databases may not be
passed on, not even in part.
"""

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import click
import numpy as np
import scipy.sparse as sp

MAGIC = b"FLCACSC1"


@dataclass
class Exchanges:
    """The technosphere exchanges one by one, before those of one entry are summed."""

    row: np.ndarray
    col: np.ndarray
    amount: np.ndarray  # signed as in A
    sigma: np.ndarray  # of the lognormal distribution; 0: no uncertainty, or another type


@dataclass
class Matrices:
    """What a pipeline builds."""

    technosphere: sp.csc_matrix
    biosphere: sp.csc_matrix | None = None  # flows x columns of A
    characterization: sp.csr_matrix | None = None  # indicators x flows
    exchanges: Exchanges | None = None
    # what the columns of A and the rows of B are, for the check against published results
    products: list[Any] = field(default_factory=list)
    flows: list[Any] = field(default_factory=list)
    # what the build counted, by what it is, such as the exchanges it cut off: printed
    counts: dict[str, int] = field(default_factory=dict)


def sum_exchanges(amounts, rows, cols, shape, *, keep_zeros=False) -> sp.csc_matrix:
    """The matrix with the sum of the exchanges of each entry. The only place that sums them:
    the last bits of a sum depend on the order of its terms and on the library."""
    matrix = sp.coo_matrix((amounts, (rows, cols)), shape=shape, dtype=np.float64).tocsc()
    matrix.sum_duplicates()
    if not keep_zeros:
        matrix.eliminate_zeros()
    return matrix


def identity_minus(coefficients: np.ndarray) -> sp.csc_matrix:
    """I - Z, for a dense table Z of input-output coefficients."""
    identity = sp.identity(len(coefficients), format="csc")
    matrix = (identity - sp.csc_matrix(coefficients)).tocsc()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    return matrix


def check(matrices: Matrices) -> None:
    """The contract of every dataset. Raises an error that names the first violations."""
    a, b, c = matrices.technosphere, matrices.biosphere, matrices.characterization
    n = a.shape[0]
    _require(a.shape == (n, n), f"A is not square: {a.shape[0]} x {a.shape[1]}")
    _check_entries("A", a)
    _require_none("A stores a zero at entry", a.data == 0)
    _require_none("A has no entry in column", np.diff(a.indptr) == 0)
    _require_none("A has no entry in row", np.bincount(a.indices, minlength=n) == 0)
    if b is not None:
        _check_entries("B", b)
        _require(b.shape[1] == n, f"B has {b.shape[1]} columns and A {n}")
    if c is not None:
        _check_entries("C", c)
        _require(b is not None, "C without B")
        _require(b is None or c.shape[1] == b.shape[0], "the columns of C are not the rows of B")
    if matrices.exchanges is not None:
        e = matrices.exchanges
        _require_none(
            "sigma is negative or not finite at exchange", ~(e.sigma >= 0) | np.isinf(e.sigma)
        )
        _require(
            same_bits(sum_exchanges(e.amount, e.row, e.col, a.shape), a),
            "the exchanges do not sum to A",
        )


def _check_entries(name: str, matrix: sp.csc_matrix | sp.csr_matrix) -> None:
    _require_none(f"{name} is not finite at entry", ~np.isfinite(matrix.data))
    # rows of a column (columns of a row for C): each greater than the one before it
    not_greater = np.diff(matrix.indices) <= 0
    starts = matrix.indptr[1:-1]
    not_greater[starts[(starts > 0) & (starts < matrix.nnz)] - 1] = False
    _require_none(f"{name} is not sorted, or holds an entry twice, after entry", not_greater)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise click.ClickException(message)


def _require_none(message: str, wrong: np.ndarray) -> None:
    where = np.flatnonzero(wrong)
    first = ", ".join(str(i) for i in where[:5])
    _require(where.size == 0, f"{message} {first} ({where.size} in all)")


def same_bits(a: sp.csc_matrix, b: sp.csc_matrix) -> bool:
    return (
        a.shape == b.shape
        and np.array_equal(a.indptr, b.indptr)
        and np.array_equal(a.indices, b.indices)
        and a.data.tobytes() == b.data.tobytes()
    )


def write_csc(matrix: sp.csc_matrix, path: Path) -> None:
    """The file the benchmark program reads (crates/test-matrices/src/matrix_file.rs)."""
    with path.open("wb") as f:
        f.write(MAGIC + struct.pack("<QQ", matrix.shape[0], matrix.nnz))
        f.write(matrix.indptr.astype("<u8").tobytes())
        f.write(matrix.indices.astype("<u4").tobytes())
        f.write(matrix.data.astype("<f8").tobytes())


def read_size(path: Path) -> tuple[int, int]:
    """n and the number of entries, from the header of a `.csc` file."""
    with path.open("rb") as f:
        header = f.read(24)
    if len(header) < 24 or header[:8] != MAGIC:
        raise click.ClickException(f"{path.name} is not a matrix in the format {MAGIC.decode()}")
    n, entries = struct.unpack("<QQ", header[8:])
    return n, entries


def read_csc(path: Path) -> sp.csc_matrix:
    n, entries = read_size(path)
    data = path.read_bytes()
    indptr = np.frombuffer(data, "<u8", n + 1, 24).astype(np.int64)
    indices = np.frombuffer(data, "<u4", entries, 24 + 8 * (n + 1)).astype(np.int64)
    values = np.frombuffer(data, "<f8", entries, 24 + 8 * (n + 1) + 4 * entries)
    return sp.csc_matrix((values, indices, indptr), shape=(n, n))
