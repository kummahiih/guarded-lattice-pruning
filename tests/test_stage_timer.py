import unittest
from contextvars import Context
from unittest.mock import Mock, patch

from guarded_lattice_pruning import _stage_timer as timer


class StageTimerTests(unittest.TestCase):
    def test_nesting_and_repeated_names_accumulate_exclusive_time(self):
        events = []
        ticks = iter((1, 2, 4, 5, 8, 14, 16, 18))

        def clock():
            events.append("clock")
            return next(ticks)

        with patch.object(timer, "perf_counter", clock):
            with timer.stage_timer(lambda: events.append("sync")) as seconds:
                with timer.stage("plan"):
                    with timer.stage("scores"):
                        with timer.stage("transfer"):
                            pass
                with timer.stage("transfer"):
                    pass
        self.assertEqual(seconds, {"plan": 7, "scores": 5, "transfer": 3})
        self.assertEqual(events, ["sync", "clock"] * 8)

    def test_disabled_timer_and_separate_context_skip_all_boundaries(self):
        def unmeasured():
            with timer.stage("scores"):
                pass

        sync = Mock()
        with patch.object(timer, "perf_counter") as clock:
            with timer.stage_timer(sync) as outer:
                Context().run(unmeasured)
                with timer.stage_timer(None) as disabled:
                    unmeasured()
            unmeasured()
        self.assertEqual(outer, {})
        self.assertEqual(disabled, {})
        sync.assert_not_called()
        clock.assert_not_called()

    def test_exceptions_restore_enclosing_stage_and_remove_timer(self):
        with patch.object(timer, "perf_counter", side_effect=(1, 2, 4, 5, 8, 11)):
            with self.assertRaisesRegex(RuntimeError, "failed plan"):
                with timer.stage_timer(lambda: None) as seconds:
                    with timer.stage("plan"):
                        with self.assertRaises(ValueError), timer.stage("candidate"):
                            raise ValueError
                        with timer.stage("fallback"):
                            pass
                        raise RuntimeError("failed plan")
            with timer.stage("outside"):
                pass
        self.assertEqual(seconds, {"candidate": 2, "fallback": 3, "plan": 5})
