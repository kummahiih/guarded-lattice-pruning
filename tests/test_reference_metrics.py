import unittest
from fractions import Fraction
from io import StringIO
from unittest.mock import patch

from tools import reference_comparison as comparison
from tools.profile_reference import counts
from tools.reference_networks import network_results


class ReferenceMetricTests(unittest.TestCase):
    def test_a_reachable_pair_and_segment_veto(self):
        row = comparison.metrics(
            (0, 2, 1), (1, 0, 2),
            (0, Fraction(11, 9), 23, 26), (0, 3, Fraction(38, 9), 26),
        )
        gain = Fraction(169, 9)
        self.assertEqual(row["gains"], (0, Fraction(-16, 9), gain, 0))
        self.assertEqual((row["distinct"], row["wins"], row["ties"]), (2, 1, 0))
        self.assertEqual(row["win_rate"], Fraction(1, 2))
        self.assertEqual((row["reachable_wins"], row["reachability"]), (1, 1))
        segment, best = row["segment"], row["two_pass"]
        self.assertEqual(segment["accepted"], 0)
        self.assertEqual(segment["missed_gain"], gain)
        self.assertIsNone(segment["gain_per_accepted"])
        self.assertEqual(best["gains"], (0, 0, gain, 0))
        self.assertEqual(best["acceptance"], Fraction(1, 2))
        self.assertEqual(best["win_selection"], 1)
        self.assertEqual(best["gain_per_accepted"], gain)
        self.assertEqual(best["mean_gain"], gain / 4)

    def test_dead_end_win_cannot_extend_to_a_safe_pair(self):
        # test_two_pass_guard.py, test_backward_veto_prevents_dead_end
        row = comparison.metrics(
            (0, 1, 2, 3), (3, 0, 1, 2), (0, 2, 4, 6, 8), (0, 1, 5, 7, 8),
        )
        self.assertEqual((row["distinct"], row["wins"], row["reachable_wins"]), (3, 1, 0))
        self.assertEqual(row["reachability"], 0)
        for guard in ("segment", "two_pass"):
            self.assertEqual(row[guard]["win_selection"], 0)
            self.assertEqual(row[guard]["missed_gain"], 1)
            self.assertEqual(row[guard]["gains"], (0,) * 5)

    def test_one_of_two_wins_is_blocked_by_an_earlier_rank(self):
        # Forward veto from test_two_pass_guard.py, followed by a safe swap.
        row = comparison.metrics(
            (0, 1, 2, 3, 4), (1, 2, 0, 4, 3), (0, 1, 4, 6, 9, 10), (0, 2, 3, 6, 7, 10),
        )
        self.assertEqual(row["win_rate"], Fraction(2, 3))
        self.assertEqual(row["reachability"], Fraction(1, 2))
        for guard in ("segment", "two_pass"):
            self.assertEqual(row[guard]["acceptance"], Fraction(1, 3))
            self.assertEqual(row[guard]["win_selection"], Fraction(1, 2))
            self.assertEqual(row[guard]["gains"], (0, 0, 0, 0, 2, 0))
            self.assertEqual(row[guard]["missed_gain"], 1)

    def test_no_distinct_masks_has_undefined_acceptance(self):
        row = comparison.metrics((0, 1), (0, 1), (0, 1, 2), (0, 1, 2))
        self.assertEqual((row["distinct"], row["wins"], row["ties"]), (0, 0, 0))
        self.assertIsNone(row["win_rate"])
        self.assertIsNone(row["reachability"])
        for guard in ("segment", "two_pass"):
            self.assertIsNone(row[guard]["acceptance"])
            self.assertIsNone(row[guard]["win_selection"])
            self.assertIsNone(row[guard]["gain_per_accepted"])
            self.assertEqual(row[guard]["mean_gain"], 0)

    def test_only_distinct_tie_counts_after_orders_rejoin(self):
        row = comparison.metrics((0, 1, 2), (1, 0, 2), (0, 1, 2, 3), (0, 1, 2, 3))
        self.assertEqual((row["distinct"], row["wins"], row["ties"]), (1, 0, 1))
        self.assertEqual(row["win_rate"], 0)
        self.assertIsNone(row["reachability"])
        for guard in ("segment", "two_pass"):
            selected = row[guard]
            self.assertEqual((selected["selected_ties"], selected["selected_wins"]), (1, 0))
            self.assertEqual(selected["acceptance"], 1)
            self.assertEqual(selected["gain_per_accepted"], 0)
            self.assertIsNone(selected["win_selection"])

    def test_tiny_win_is_exact_and_shared_loss_conflicts_are_rejected(self):
        gap = Fraction(1, 2**60)
        row = comparison.metrics((0, 1), (1, 0), (0, 1, 2), (0, 1 - gap, 2))
        self.assertEqual(row["two_pass"]["gain_per_accepted"], gap)
        with self.assertRaises(ValueError):
            comparison.metrics((0, 1), (1, 0), (0, 1, 2), (0, 1, 2 - gap))


class FixedComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = comparison.fixtures()

    def test_gain_trace_records_distinct_tie_and_omits_shared_masks(self):
        record = comparison.compare(self.inputs["B"], range(3), 3)
        stream = StringIO()
        comparison.write_gains([dict(case="B", **record)], stream)
        self.assertEqual(stream.getvalue().splitlines()[1:], ["B,swap,1,0,0,0"])

    def test_e_greedy_and_flag_cross_under_both_guards(self):
        report = comparison.compare(self.inputs["E"], (2, 3), 3)
        greedy, flag = report["greedy"], report["global"]
        self.assertEqual(greedy["losses"][2:4], (10, Fraction(335, 16)))
        self.assertEqual(flag["losses"][2:4], (Fraction(79, 4), 20))
        self.assertEqual(flag["exposed_ranks"], (0, 1, 3, 5))
        for guard in ("segment", "two_pass"):
            self.assertEqual(greedy[guard]["gains"][2:4], (Fraction(39, 4), Fraction(77, 16)))
            self.assertEqual(flag[guard]["gains"][2:4], (0, Fraction(23, 4)))
        self.assertEqual(report["window"]["distinct"], 0)

    def test_f_global_fallback_is_separate_from_window_selection(self):
        report = comparison.compare(self.inputs["F"], (2,), 3)
        self.assertIn("eight", report["global"]["static_fallback"])
        window = report["window"]
        self.assertEqual(window["fallback_windows"], ())
        self.assertNotIn("exposed_ranks", window)
        self.assertEqual(window["segment"]["gains"][2], 0)
        self.assertEqual(window["two_pass"]["gains"][2], Fraction(169, 9))
        self.assertEqual(report["swap"]["ties"], 2)

    def test_both_g_cases_and_swaps_stay_in_the_same_windows(self):
        for name, gain in (("G-condition", 0), ("G-tie", Fraction(-1, 2))):
            report = comparison.compare(self.inputs[name], (1, 2), 2)
            self.assertEqual(report["window"]["gains"][1], gain)
            for method in ("window", "swap"):
                self.assertCountEqual(report[method]["order"][:2], report["static_order"][:2])
        self.assertEqual(comparison.swap_order(tuple(range(8)), 3), (1, 0, 2, 4, 3, 5, 7, 6))

    def test_interleaved_groups_and_matched_budgets(self):
        inputs = comparison.matrix_case(6, 3)
        self.assertEqual(inputs[2], ((0, 3), (1, 4), (2, 5)))
        report = comparison.compare(inputs, (0, 1, 3), 2)
        self.assertEqual(report["realized"], report["requested"])
        self.assertEqual(report["retained_widths"], (6, 4, 0))
        with patch.object(comparison.glp, "shared_static_order", return_value=((), ())):
            with self.assertRaisesRegex(AssertionError, "static scores"):
                comparison.compare(inputs, (1,), 2)

    def test_actual_calls_include_generators_and_planner_imports(self):
        inputs = self.inputs["A"]
        self.assertEqual(counts(lambda: comparison.direct_static(inputs, (2,))), (8, 0, 0, 0))
        for method, expected in (
            ("shared", (1, 1, 0, 0)), ("global", (1, 2, 1, 7)),
            ("window", (1, 2, 1, 7)), ("greedy", (7, 2, 0, 0)),
        ):
            with self.subTest(method=method):
                actual = counts(lambda: comparison.prepare(inputs, (2,), method, 3))
                self.assertEqual(actual, expected)

    def test_physical_reductions_and_d_probe(self):
        rows = {(r["network"], r["method"]): r for r in network_results()}
        self.assertEqual(len(rows), 6)
        for name, before, after in (("D", 12, 4), ("E", 30, 12)):
            self.assertEqual(rows[name, "original"]["weights"], before)
            for method in ("static", "two-pass"):
                self.assertEqual(rows[name, method]["weights"], after)
        self.assertLess(rows["D", "two-pass"]["mse"], rows["D", "static"]["mse"])
        self.assertEqual(rows["D", "static"]["squared_error"], 0)
        self.assertEqual(rows["D", "two-pass"]["squared_error"], 4)
