"""Exact two-layer ReLU networks with physically reduced hidden width."""

from collections.abc import Iterable, Sequence
from fractions import Fraction
from typing import NamedTuple

from ._linalg import dot, exact_matrix
from .planner import Plan, plan


_Vector = Sequence[int | Fraction]
_Matrix = Sequence[_Vector]


def _layer(weights, bias, name):
    weights = exact_matrix(weights, f"{name} weights")
    bias, = exact_matrix((bias,), f"{name} bias")
    if len(bias) != len(weights):
        raise ValueError(f"{name} needs one bias per weight row")
    return weights, bias


class Network(NamedTuple):
    """Two affine layers with a ReLU between them, stored in output-row order."""

    producer_weights: tuple[tuple[Fraction, ...], ...]
    producer_bias: tuple[Fraction, ...]
    consumer_weights: tuple[tuple[Fraction, ...], ...]
    consumer_bias: tuple[Fraction, ...]

    def _hidden(self, row):
        if len(row) != len(self.producer_weights[0]):
            raise ValueError("input width must match the producer")
        return tuple(
            max(0, dot(weights, row) + bias)
            for weights, bias in zip(self.producer_weights, self.producer_bias)
        )

    def __call__(self, row: _Vector) -> tuple[Fraction, ...]:
        """Evaluate one input using just the stored weights and biases."""
        inputs, = exact_matrix((row,), "input")
        hidden = self._hidden(inputs)
        return tuple(
            dot(weights, hidden) + bias
            for weights, bias in zip(self.consumer_weights, self.consumer_bias)
        )

    def calibration_moment(
        self, rows: Iterable[_Vector],
    ) -> tuple[tuple[Fraction, ...], ...]:
        """Return the uncentered mean outer product of post-ReLU activations.

        One pass needs the current input and activations, a row count and
        O(width²) accumulator entries. The count and exact numerators and
        denominators can grow in bit length as more rows arrive.
        """
        width = len(self.producer_weights)
        totals = [[0] * width for _ in range(width)]
        count = 0
        for row in rows:
            inputs, = exact_matrix((row,), "calibration rows")
            hidden = self._hidden(inputs)
            for i, x in enumerate(hidden):
                for j in range(i + 1):
                    totals[i][j] += x * hidden[j]
            count += 1
        if not count:
            raise ValueError("calibration rows must be nonempty")

        # Normalize each distinct entry once and mirror the lower triangle.
        for i in range(width):
            for j in range(i + 1):
                totals[i][j] = totals[j][i] = Fraction(totals[i][j], count)
        return tuple(map(tuple, totals))


def compact_network(
    producer_weights: _Matrix,
    producer_bias: _Vector,
    consumer_weights: _Matrix,
    consumer_bias: _Vector,
    calibration_rows: Iterable[_Vector],
    budget: int,
    *,
    candidate: str | Sequence[int] | None = "exact",
    guard: str = "two_pass",
) -> tuple[Network, Plan]:
    """Delete hidden channels and return the reduced network and its plan.

    Supply a nonempty iterable of calibration rows of integers or Fractions.
    It is consumed once. The hidden moment must be positive definite and
    at least one channel must survive. Pass a permutation of hidden
    channel IDs as candidate to guard it against static sensitivity, or
    candidate=None for static refitting alone. Loss measures output fidelity
    on these rows only. Task performance and latency require separate evaluation.

    >>> from guarded_lattice_pruning import compact_network
    >>> identity = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    >>> rows = ((1, 0, 2),) * 2 + ((1, 0, 1), (1, 0, 0)) + ((0, 1, 0),) * 3
    >>> model, result = compact_network(
    ...     identity, (0, 0, 0), ((1, 1, 1),), (5,), rows, budget=2,
    ... )
    >>> result.fits[2]
    ((2,), ((Fraction(14, 9),),), Fraction(38, 63))
    >>> model((0, 0, 9))
    (Fraction(19, 1),)

    Here the producer shrinks from (3, 3) to (1, 3) and the consumer from
    (1, 3) to (1, 1), leaving four of the original twelve weights.
    """
    producer, hidden_bias = _layer(producer_weights, producer_bias, "producer")
    consumer, output_bias = _layer(consumer_weights, consumer_bias, "consumer")
    width = len(producer)
    if len(consumer[0]) != width:
        raise ValueError("the consumer needs one column per hidden channel")
    if type(budget) is not int:
        raise TypeError("budget must be an integer")
    if not 0 <= budget < width:
        raise ValueError(f"budget must be between 0 and {width - 1}")

    original = Network(producer, hidden_bias, consumer, output_bias)
    moment = original.calibration_moment(calibration_rows)
    groups = tuple((i,) for i in range(width))
    result = plan(consumer, moment, groups, (budget,), candidate=candidate, guard=guard)
    retained, fitted, _ = result.fits[budget]
    compact = Network(
        tuple(producer[i] for i in retained),
        tuple(hidden_bias[i] for i in retained),
        fitted,
        output_bias,
    )
    return compact, result
