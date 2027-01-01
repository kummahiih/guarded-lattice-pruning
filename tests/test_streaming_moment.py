import unittest
from fractions import Fraction
from itertools import chain, repeat
from unittest.mock import patch

from guarded_lattice_pruning import compact_network, plan
from guarded_lattice_pruning.network import Network


def _identity_network(weights, bias):
    indices = range(len(weights))
    identity = tuple(tuple(int(i == j) for j in indices) for i in indices)
    return Network(identity, (0,) * len(weights), (weights,), (bias,))


NETWORK_D = _identity_network((1, 1, 1), 5)
ROWS_D = (
    (1, 0, 2), (1, 0, 2), (1, 0, 1), (1, 0, 0),
    (0, 1, 0), (0, 1, 0), (0, 1, 0),
)
NETWORK_E = _identity_network((1, 1, -1, 1, 1), 0)
ROWS_E = (
    (2, 2, 0, 0, 0), (1, 1, 1, 0, 0), (1, 0, 1, 0, 0), (0, 3, 3, 0, 0),
    (0, 1, 1, 0, 0), (0, 1, 1, 0, 0),
    (0, 0, 1, 0, 0), (0, 0, 1, 0, 0), (0, 0, 1, 0, 0),
    (0, 0, 0, 4, 4), (0, 0, 0, 2, 2), (0, 0, 0, 2, 2),
    (0, 0, 0, 0, 2), (0, 0, 0, 0, 2),
)


class _OneShot:
    def __init__(self, rows):
        self.rows = iter(rows)
        self.started = False

    def __iter__(self):
        if self.started:
            raise AssertionError("calibration stream traversed twice")
        self.started = True
        return self

    def __next__(self):
        return next(self.rows)


class StreamingMomentTests(unittest.TestCase):
    def check_streams(self, network, rows, gram, budget, padded):
        moment = tuple(tuple(Fraction(x, len(rows)) for x in row) for row in gram)
        groups = tuple((i,) for i in range(len(gram)))
        expected = plan(network.consumer_weights, moment, groups, (budget,))
        for name, stream in (
            ("list", lambda: list(rows)),
            ("generator", lambda: (row for row in rows)),
            ("uneven", lambda: chain(rows[:1], rows[1:4], rows[4:])),
            ("repeated", lambda: chain.from_iterable(repeat(rows, 3))),
        ):
            with self.subTest(stream=name):
                actual = network.calibration_moment(stream())
                self.assertEqual(actual, moment)
                for entry in chain.from_iterable(actual):
                    self.assertIsInstance(entry, Fraction)
                model, result = compact_network(*network, stream(), budget)
                self.assertEqual(result, expected)
                self.assertEqual(model.consumer_bias, network.consumer_bias)
                for row in rows:
                    output = sum(
                        w * max(0, x) for w, x in zip(padded, row, strict=True)
                    )
                    self.assertEqual(model(row), (output + network.consumer_bias[0],))

    def test_fixture_d(self):
        gram = ((4, 0, 5), (0, 3, 0), (5, 0, 9))
        self.check_streams(NETWORK_D, ROWS_D, gram, 2, (0, 0, Fraction(14, 9)))

    def test_fixture_e(self):
        gram = (
            (6, 5, 2, 0, 0),
            (5, 16, 12, 0, 0),
            (2, 12, 16, 0, 0),
            (0, 0, 0, 24, 24),
            (0, 0, 0, 24, 32),
        )
        self.check_streams(NETWORK_E, ROWS_E, gram, 3, (0, 0, 0, 1, 1))

    def test_one_pass_finishes_each_row_before_requesting_the_next(self):
        hidden = Network._hidden
        buffer = []

        def reusable_hidden(model, row):
            buffer[:] = hidden(model, row)
            return buffer

        def rows():
            for row in ROWS_D:
                yield row
                self.assertTrue(buffer, "requested another row before computing ReLU")
                # A deferred outer product would now lose these activations.
                buffer.clear()

        with patch.object(Network, "_hidden", reusable_hidden):
            model, result = compact_network(*NETWORK_D, _OneShot(rows()), 2)
        fit = ((2,), ((Fraction(14, 9),),), Fraction(38, 63))
        self.assertEqual(result.fits[2], fit)
        self.assertEqual(model((0, 0, 9)), (19,))

    def test_rational_rows_and_bias_before_relu(self):
        half = Fraction(1, 2)
        network = Network(((1,), (-1,)), (half, half), ((1, 2),), (Fraction(-2, 3),))
        rows = ((-1,), (0,), (half,))
        # Hidden rows are (0, 3/2), (1/2, 1/2) and (1, 0).
        cross = Fraction(1, 12)
        expected = ((Fraction(5, 12), cross), (cross, Fraction(5, 6)))
        self.assertEqual(network.calibration_moment(_OneShot(rows)), expected)
        model, result = compact_network(*network, _OneShot(rows), 1)
        fit = ((1,), ((Fraction(21, 10),),), Fraction(49, 120))
        self.assertEqual(result.fits[1], fit)
        self.assertEqual(model((half,)), network.consumer_bias)

    def test_empty_stream_and_invalid_last_row_fail_before_planning(self):
        with patch("guarded_lattice_pruning.network.plan") as planner:
            for rows, error in (
                ((), ValueError),
                (ROWS_D + ((1, 2),), ValueError),
                (ROWS_D + ((1, 2, False),), TypeError),
                (ROWS_D + ((1, 2, 0.5),), TypeError),
            ):
                with self.subTest(rows=rows):
                    with self.assertRaises(error):
                        NETWORK_D.calibration_moment(iter(rows))
                    with self.assertRaises(error):
                        compact_network(*NETWORK_D, iter(rows), 1)
            planner.assert_not_called()

    def test_singular_moment_is_collectible_but_cannot_be_planned(self):
        rows = ((1, 0, 0), (-1, 0, 0))
        expected = ((Fraction(1, 2), 0, 0), (0, 0, 0), (0, 0, 0))
        self.assertEqual(NETWORK_D.calibration_moment(iter(rows)), expected)
        with self.assertRaisesRegex(ValueError, "positive definite"):
            compact_network(*NETWORK_D, iter(rows), 0)
