"""Exact fixed-bias reconstruction for small positive definite moments."""

from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction


def _matrix(rows, name):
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


def _partition(d, deleted):
    if isinstance(deleted, (str, bytes, bytearray, Mapping)):
        raise TypeError("deleted must contain coordinate IDs")
    removed = set()
    for i in deleted:
        if type(i) is not int:
            raise TypeError("deleted coordinate IDs must be integers")
        if not 0 <= i < d or i in removed:
            raise ValueError(f"deleted coordinate IDs must be distinct and in range({d})")
        removed.add(i)
    retained = tuple(i for i in range(d) if i not in removed)
    return retained, tuple(sorted(removed))


def _factor(H, order):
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


def _solve(lu, rhs):
    """Solve the leading block of size len(rhs) by forward and back substitution."""
    n = len(rhs)
    for i in range(n):
        rhs[i] -= sum(lu[i][j] * rhs[j] for j in range(i))
    for i in reversed(range(n)):
        rhs[i] -= sum(lu[i][j] * rhs[j] for j in range(i + 1, n))
        rhs[i] /= lu[i][i]
    return tuple(rhs)


def _dot(left, right):
    return sum(x * y for x, y in zip(left, right))


def refit(
    W: Sequence[Sequence[int | Fraction]],
    H: Sequence[Sequence[int | Fraction]],
    deleted: Iterable[int],
) -> tuple[tuple[int, ...], tuple[tuple[Fraction, ...], ...], Fraction]:
    """Return retained IDs in input order, compact weight rows and summed loss.

    W is m-by-d and H is the d-by-d uncentered input moment. Both must be
    nonempty. The full moment must be symmetric positive definite, as this
    path does not support rank-deficient moments. Only the distinct zero-based
    coordinates in deleted are excluded from the fit. Output bias stays fixed.
    """
    W = _matrix(W, "W")
    H = _matrix(H, "H")
    d = len(W[0])
    if len(H) != d or len(H[0]) != d:
        raise ValueError(f"H must be {d}-by-{d} to match W")
    if H != tuple(zip(*H)):
        raise ValueError("H must be symmetric")

    retained, removed = _partition(d, deleted)
    # Putting T first factors H_TT while still checking every pivot of H.
    lu = _factor(H, retained + removed)
    fitted = []
    loss = Fraction(0)
    for row in W:
        rhs = [_dot(H[i], row) for i in retained]
        compact = _solve(lu, rhs)
        fitted.append(compact)

        # Subtract the zero-padded fit and measure its error in the original H.
        residual = list(row)
        for i, value in zip(retained, compact):
            residual[i] -= value
        loss += sum(r * _dot(h, residual) for r, h in zip(residual, H))
    return retained, tuple(fitted), loss
