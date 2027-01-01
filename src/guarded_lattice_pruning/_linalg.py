"""Exact matrix checks and operations shared by the reference routines."""

from collections.abc import Sequence
from fractions import Fraction


def exact_matrix(rows, name):
    """Validate a nonempty rectangular matrix and freeze its entries as Fractions."""
    if not isinstance(rows, Sequence) or not all(
        isinstance(row, Sequence) and not isinstance(row, (str, bytes, bytearray))
        for row in rows
    ):
        raise TypeError(f"{name} must be a sequence of rows")
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError(f"{name} must be a nonempty rectangular matrix")
    if any(type(x) not in (int, Fraction) for row in rows for x in row):
        raise TypeError(f"{name} entries must be integers or Fractions")
    return tuple(tuple(map(Fraction, row)) for row in rows)


def exact_matrices(W, H):
    """Freeze compatible weights and a symmetric moment. Factorization checks SPD."""
    W = exact_matrix(W, "W")
    H = exact_matrix(H, "H")
    d = len(W[0])
    if len(H) != d or len(H[0]) != d:
        raise ValueError(f"H must be {d}-by-{d} to match W")
    if H != tuple(zip(*H)):
        raise ValueError("H must be symmetric")
    return W, H


def dot(left, right):
    return sum(x * y for x, y in zip(left, right, strict=True))


def factor_spd(H, order):
    """Factor the reordered symmetric moment as LU, storing L below the diagonal."""
    lu = [[H[i][j] for j in order] for i in order]
    for k, pivot_row in enumerate(lu):
        # For a symmetric matrix, positive pivots certify positive definiteness.
        if pivot_row[k] <= 0:
            raise ValueError("H must be positive definite")
        for i in range(k + 1, len(lu)):
            lu[i][k] /= pivot_row[k]
            for j in range(k + 1, len(lu)):
                lu[i][j] -= lu[i][k] * pivot_row[j]
    return lu


def solve(lu, rhs):
    """Solve the leading block matching the number of entries in rhs."""
    rhs = list(rhs)
    n = len(rhs)
    for i in range(n):
        rhs[i] -= sum(lu[i][j] * rhs[j] for j in range(i))
    for i in reversed(range(n)):
        rhs[i] -= sum(lu[i][j] * rhs[j] for j in range(i + 1, n))
        rhs[i] /= lu[i][i]
    return tuple(rhs)
