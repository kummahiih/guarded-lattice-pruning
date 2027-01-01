import unittest
from copy import deepcopy
from fractions import Fraction

from guarded_lattice_pruning import compact_network


IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
NETWORK_D = (IDENTITY, (0, 0, 0), ((1, 1, 1),), (5,))
ROWS_D = (
    (1, 0, 2), (1, 0, 2), (1, 0, 1), (1, 0, 0),
    (0, 1, 0), (0, 1, 0), (0, 1, 0),
)


def _weight_count(network):
    producer, _, consumer, _ = network
    return sum(len(row) for row in producer + consumer)


class CompactNetworkTests(unittest.TestCase):
    def test_zero_deletion_preserves_network_and_fixture_d_moment(self):
        model, result = compact_network(*NETWORK_D, ROWS_D, budget=0)
        self.assertEqual(model, NETWORK_D)
        self.assertEqual(result.fits, {0: ((0, 1, 2), ((1, 1, 1),), 0)})
        H = ((4, 0, 5), (0, 3, 0), (5, 0, 9))
        expected = tuple(tuple(Fraction(x, 7) for x in row) for row in H)
        self.assertEqual(model.calibration_moment(ROWS_D), expected)
        for row in ROWS_D + ((-2, 1, 3),):
            self.assertEqual(model(row), (5 + sum(max(0, x) for x in row),))

    def test_moment_uses_relu_after_producer_bias(self):
        # The preactivations are -1 and 1/2. Only the latter contributes.
        rows = ((0,), (Fraction(3, 4),))
        model, result = compact_network(
            ((2,),), (-1,), ((-3,),), (Fraction(1, 2),), rows, 0,
        )
        self.assertEqual(model.calibration_moment(rows), ((Fraction(1, 8),),))
        # The planner still scores full deletion, with loss (-3)^2 times H.
        self.assertEqual(result.losses, (0, Fraction(9, 8)))
        self.assertEqual(model(rows[0]), (Fraction(1, 2),))
        self.assertEqual(model(rows[1]), (-1,))

    def test_two_pass_physically_narrows_both_layers(self):
        model, result = compact_network(*NETWORK_D, ROWS_D, budget=2)
        self.assertEqual(result.order, (0, 1, 2))
        fit = ((2,), ((Fraction(14, 9),),), Fraction(38, 63))
        self.assertEqual(result.fits, {2: fit})
        self.assertEqual(model.producer_weights, ((0, 0, 1),))
        self.assertEqual(model.producer_bias, (0,))
        self.assertEqual(model.consumer_weights, ((Fraction(14, 9),),))
        self.assertEqual(model.consumer_bias, (5,))
        self.assertEqual(_weight_count(NETWORK_D), 12)
        self.assertEqual(_weight_count(model), 4)
        self.assertEqual(model((0, 0, 9)), (19,))
        self.assertEqual(model((0, 0, -9)), (5,))

    def test_padded_refits_and_measured_calibration_errors(self):
        for options, padded, expected in (
            ({}, (0, 0, Fraction(14, 9)), Fraction(38, 63)),
            ({"candidate": None}, (0, 1, 0), Fraction(23, 7)),
            ({"guard": "segment"}, (0, 1, 0), Fraction(23, 7)),
        ):
            with self.subTest(options=options):
                model, result = compact_network(*NETWORK_D, ROWS_D, 2, **options)
                squared_error = Fraction(0)
                for row in ROWS_D:
                    hidden = tuple(max(0, x) for x in row)
                    original = 5 + sum(hidden)
                    refitted = 5 + sum(w * h for w, h in zip(padded, hidden))
                    output, = model(row)
                    self.assertEqual(output, refitted)
                    squared_error += (output - original) ** 2
                self.assertEqual(squared_error / len(ROWS_D), expected)
                self.assertEqual(result.losses[2], expected)
                self.assertEqual(result.static_losses[2], Fraction(23, 7))

    def test_noncontiguous_rows_keep_their_bias_and_consumer_column_order(self):
        # Post-ReLU rows are the identity. Deletion order ends in (2, 0).
        rows = ((0, 1, -4), (-2, 3, -4), (-2, 1, -2))
        model, result = compact_network(
            IDENTITY, (1, -2, 3), ((3, 1, 0), (4, 0, 2)), (7, -2), rows, 1,
        )
        self.assertEqual(result.order, (1, 2, 0))
        self.assertEqual(result.fits[1], ((0, 2), ((3, 0), (4, 2)), Fraction(1, 3)))
        self.assertEqual(model.producer_weights, (IDENTITY[0], IDENTITY[2]))
        self.assertEqual(model.producer_bias, (1, 3))
        self.assertEqual(model.consumer_weights, ((3, 0), (4, 2)))
        self.assertEqual(model.consumer_bias, (7, -2))
        self.assertEqual(model((1, 3, -2)), (13, 8))
        self.assertEqual(model((-2, 1, -4)), (7, -2))

    def test_mutable_inputs_are_unchanged_and_not_needed_for_forward(self):
        inputs = (
            [list(row) for row in IDENTITY], [0, 0, 0], [[1, 1, 1]], [5],
            [list(row) for row in ROWS_D],
        )
        before = deepcopy(inputs)
        model, _ = compact_network(*inputs, 2)
        self.assertEqual(inputs, before)
        inputs[0][2][2] = inputs[1][2] = inputs[2][0][2] = inputs[3][0] = 100
        inputs[4].clear()
        self.assertEqual(model((0, 0, 9)), (19,))

    def test_empty_incompatible_and_singular_calibration(self):
        for rows in ((), ((1, 2),), ROWS_D + ((0, 1),)):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                compact_network(*NETWORK_D, rows, 1)
        with self.assertRaisesRegex(ValueError, "positive definite"):
            compact_network(*NETWORK_D, ((1, 0, 0), (0, 1, -2)), 0)

    def test_incompatible_layer_and_forward_dimensions(self):
        for index, value in (
            (0, ()), (0, ((1, 0), (1,), (0, 1))), (1, (0, 0)),
            (2, ((1, 1),)), (2, ()), (3, (5, 6)),
        ):
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                network = list(NETWORK_D)
                network[index] = value
                compact_network(*network, ROWS_D, 1)
        model, _ = compact_network(*NETWORK_D, ROWS_D, 2)
        for row in ((1,), (1, 2, 3, 4)):
            with self.subTest(row=row), self.assertRaises(ValueError):
                model(row)

    def test_budget_must_leave_at_least_one_hidden_channel(self):
        for budget in (-1, 3, 4):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                compact_network(*NETWORK_D, ROWS_D, budget)
        for budget in (True, 1.0, Fraction(1)):
            with self.subTest(budget=budget), self.assertRaises(TypeError):
                compact_network(*NETWORK_D, ROWS_D, budget)

    def test_exact_inputs_required_before_arithmetic(self):
        model, _ = compact_network(*NETWORK_D, ROWS_D, 2)
        for invalid in (False, 1.0, "1"):
            for index, value in (
                (0, ((invalid, 0, 0),) + IDENTITY[1:]), (1, (invalid, 0, 0)),
                (2, ((invalid, 1, 1),)), (3, (invalid,)),
                (4, ROWS_D + ((invalid, 0, 0),)),
            ):
                with self.subTest(index=index, invalid=invalid):
                    inputs = [*NETWORK_D, ROWS_D]
                    inputs[index] = value
                    with self.assertRaises(TypeError):
                        compact_network(*inputs, 2)
            with self.assertRaises(TypeError):
                model((invalid, 0, 9))
