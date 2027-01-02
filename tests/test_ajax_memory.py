"""AJAX-03 uses byte arithmetic only, including for the 32-block example."""

from fractions import Fraction
import unittest

from guarded_lattice_pruning.ajax_memory import estimate_ajax_workspace
from guarded_lattice_pruning.gpu_memory import MemoryPolicy


MiB = 1 << 20
GiB = 1 << 30
DESKTOP = MemoryPolicy(
    free_gpu_bytes=11 * GiB, device_reserve_bytes=GiB,
    context_bytes=512 * MiB, other_model_bytes=512 * MiB,
    allocator_bytes=GiB, solver_bytes=512 * MiB, host_workspace_bytes=2 * GiB,
)
TINY = dict(intermediate=8, hidden=4, group_width=2, requests=(Fraction(1, 2),),
            adapter_rank=2, window_size=2, chunk_rows=1, rhs_width=2, window_batch=1,
            policy=MemoryPolicy(free_gpu_bytes=GiB))


def tiny(**options):
    return estimate_ajax_workspace(**(TINY | options))


class AjaxWorkspaceTests(unittest.TestCase):
    def test_desktop_shape_budget_and_phases(self):
        plan = estimate_ajax_workspace(12288, 4096, policy=DESKTOP, adapter_rank=16, shifted=True)
        self.assertTrue(plan.accepted, plan.reasons)
        self.assertEqual(tuple(plan.phases), (
            "shard", "adapter", "calibration", "scores", "windows", "curve", "refit",
            "conversion", "export",
        ))
        self.assertEqual(plan.groups, 384)
        budget, = plan.budgets
        self.assertEqual(budget.deleted_groups, 48)
        self.assertEqual(budget.retained_width, 10752)
        self.assertEqual(budget.saved_weights, 18874368)
        self.assertEqual(budget.fit_bytes, 336 * MiB)
        self.assertEqual(budget.export_bytes, 252 * MiB)
        shard = plan.phases["shard"]
        self.assertEqual(shard.host["bf16_projections"], 288 * MiB)
        self.assertEqual(shard.additional_gpu["bf16_projections"], 288 * MiB)
        self.assertEqual(shard.host["bf16_projections"] - plan.export_bytes, 36 * MiB)
        work = plan.phases["windows"].additional_gpu
        self.assertEqual(work["weights"], 384 * MiB)
        self.assertEqual(work["producers"], 768 * MiB)
        for key in ("moment", "shifted_moment", "gathered_moment", "factor"):
            self.assertEqual(work[key], 1152 * MiB)
        self.assertEqual(plan.peak_gpu.stage, "windows")
        self.assertEqual(plan.peak_host.stage, "refit")
        self.assertEqual(plan.limiting_resource, "GPU process cap")
        self.assertEqual(plan.limiting_phase, "windows")
        self.assertEqual(plan.headroom["GPU process cap"], 10 * GiB - plan.peak_gpu.total_gpu_bytes)

    def test_free_device_space_can_refuse_a_plan_under_the_process_cap(self):
        busy = DESKTOP._replace(free_gpu_bytes=8 * GiB)
        plan = estimate_ajax_workspace(12288, 4096, policy=busy, adapter_rank=16, shifted=True)
        self.assertFalse(plan.accepted)
        self.assertGreater(plan.headroom["GPU process cap"], 0)
        self.assertEqual(plan.limiting_resource, "device free after reserve")
        self.assertEqual(plan.limiting_phase, "windows")
        self.assertEqual(plan.phases["windows"].rhs_width, 1)
        self.assertEqual(plan.phases["curve"].rhs_width, 1)
        self.assertTrue(plan.phases["scores"].accepted)
        self.assertTrue(plan.phases["refit"].accepted)

    def test_tiny_lifetimes_and_transfers(self):
        plan = tiny()
        self.assertTrue(plan.accepted)
        self.assertEqual(plan.budgets, ((2, 4, 48, 128, 96),))
        # BF16 base, three FP32 A/B pairs, FP64 base, one widened pair and one delta.
        adapter = plan.phases["adapter"]
        self.assertEqual(adapter.additional_gpu_bytes, 192 + 288 + 768 + 192 + 256)
        self.assertEqual(plan.phases["shard"].host_bytes, 192 + 288)
        calibration = plan.phases["calibration"]
        self.assertEqual(calibration.host_bytes, 4 * 8 + 1)
        self.assertEqual(calibration.additional_gpu_bytes, 768 + 512 + 64 + 32 + 4 * 64 + 2)
        self.assertNotIn("adapter_factors", calibration.additional_gpu)
        cast = plan.phases["conversion"]
        self.assertNotIn("moment", cast.additional_gpu)
        self.assertEqual(cast.additional_gpu_bytes, 512 + 128 + 256 + 96 + 32)
        self.assertEqual(plan.phases["export"].host_bytes, 96)
        plain = tiny(adapter_rank=0)
        self.assertEqual(plain.phases["adapter"].additional_gpu_bytes, 192 + 768)
        self.assertEqual(plain.phases["shard"].host_bytes, 192)
        with self.assertRaises(TypeError):
            plan.phases["curve"].additional_gpu["moment"] = 0

    def test_shift_lifetime_ends_before_refit(self):
        raw, shifted = tiny(), tiny(shifted=True)
        for name, phase in raw.phases.items():
            extra = 8 * 8**2 if name in ("scores", "windows", "curve") else 0
            self.assertEqual(shifted.phases[name].total_gpu_bytes, phase.total_gpu_bytes + extra)
        refit = shifted.phases["refit"].additional_gpu
        self.assertEqual(refit["moment"], refit["gathered_moment"])
        self.assertNotIn("shifted_moment", refit)

    def test_resident_allocations_and_reserves_count_once(self):
        policy = TINY["policy"]._replace(
            other_model_bytes=250, context_bytes=90, allocator_bytes=5, solver_bytes=13,
            host_workspace_bytes=100, temp_workspace_bytes=20,
        )
        base, busy = tiny(), tiny(policy=policy)
        for name, phase in base.phases.items():
            new = busy.phases[name]
            self.assertEqual(new.total_gpu_bytes - phase.total_gpu_bytes, 250 + 90 + 5 + 13)
            self.assertEqual(new.additional_gpu_bytes - phase.additional_gpu_bytes, 5 + 13)
            self.assertEqual(new.host_bytes - phase.host_bytes, 100)
            self.assertEqual(new.temp_bytes - phase.temp_bytes, 20)
        self.assertEqual(base.disk_written_bytes, busy.disk_written_bytes)

    def test_exact_caps_and_one_byte_shortfalls_at_minimum_tiles(self):
        # A single group fits the score tile. Use group width 1 so that
        # curves and refits are also at their minimum.
        policy = TINY["policy"]._replace(
            other_model_bytes=91, context_bytes=17, device_reserve_bytes=23,
            host_workspace_bytes=3, temp_workspace_bytes=5,
        )
        opts = dict(group_width=1, rhs_width=1, blocks=2)
        plan = tiny(policy=policy, **opts)
        limits = policy._replace(
            gpu_cap_bytes=plan.peak_gpu.total_gpu_bytes,
            free_gpu_bytes=plan.peak_gpu.additional_gpu_bytes + 23,
            host_cap_bytes=plan.peak_host.host_bytes,
            temp_cap_bytes=plan.peak_temp_bytes,
        )
        exact = tiny(policy=limits, **opts)
        self.assertTrue(exact.accepted)
        self.assertEqual(set(exact.headroom.values()), {0})
        for field, pool in (
            ("gpu_cap_bytes", "GPU process cap"), ("free_gpu_bytes", "device free after reserve"),
            ("host_cap_bytes", "host cap"), ("temp_cap_bytes", "temporary disk cap"),
        ):
            with self.subTest(field=field):
                short = limits._replace(**{field: getattr(limits, field) - 1})
                result = tiny(policy=short, **opts)
                self.assertFalse(result.accepted)
                self.assertEqual(result.limiting_resource, pool)
                self.assertEqual(result.headroom[pool], -1)
                self.assertIn(f"{result.limiting_phase}: {pool} exceeded by 1 byte", result.reasons)

    def test_calibration_shrinks_to_each_pool_and_stops_at_total_rows(self):
        large = tiny(chunk_rows=256, rows=10**30)
        self.assertEqual(large.phases["calibration"].chunk_rows, 256)
        self.assertEqual(large, tiny(chunk_rows=256))
        limit = tiny(chunk_rows=256, rows=32).phases["calibration"]
        self.assertEqual(limit.chunk_rows, 32)
        for field, size in (("host_cap_bytes", limit.host_bytes),
                            ("gpu_cap_bytes", limit.total_gpu_bytes)):
            with self.subTest(field=field):
                policy = TINY["policy"]._replace(**{field: size - 1})
                plan = tiny(chunk_rows=256, policy=policy)
                self.assertTrue(plan.accepted, plan.reasons)
                self.assertEqual(plan.phases["calibration"].chunk_rows, 31)

    def test_optimizer_tiles_shrink_independently(self):
        small = tiny()
        cap = small.phases["windows"].total_gpu_bytes
        policy = TINY["policy"]._replace(gpu_cap_bytes=cap)
        plan = tiny(window_batch=256, rhs_width=256, policy=policy)
        self.assertTrue(plan.accepted, plan.reasons)
        self.assertEqual(plan.phases["windows"].rhs_width, 1)
        self.assertEqual(plan.phases["scores"].rhs_width % 2, 0)
        self.assertLessEqual(plan.phases["scores"].rhs_width, 6)
        self.assertEqual(plan.phases["curve"].rhs_width, 4)
        self.assertGreater(plan.phases["refit"].rhs_width, 1)

    def test_refit_tile_includes_its_own_diagnostics(self):
        opts = dict(intermediate=64, hidden=128, group_width=1, window_size=1)
        one = tiny(**opts, rhs_width=1)
        self.assertEqual(one.peak_gpu.stage, "refit")
        cap = one.peak_gpu.total_gpu_bytes
        result = tiny(**opts, rhs_width=256, policy=TINY["policy"]._replace(gpu_cap_bytes=cap))
        self.assertTrue(result.accepted, result.reasons)
        self.assertEqual(result.phases["refit"].rhs_width, 1)
        self.assertEqual(result.phases["refit"].additional_gpu["tile_scratch"], 64)
        self.assertEqual(result.headroom["GPU process cap"], 0)

    def test_alignment_and_coalesced_budgets_charge_one_fit_per_width(self):
        requests = (Fraction(3, 8), Fraction(1, 2), Fraction(7, 8))
        result = tiny(intermediate=16, alignment=4, requests=iter(requests))
        # Halfway between 8 and 12 survivors, keep 12. Retain at least 4.
        self.assertEqual([b.retained_width for b in result.budgets], [12, 8, 4])
        more = tiny(intermediate=16, alignment=4, requests=requests + (Fraction(1, 4),))
        self.assertEqual(result, more)
        self.assertEqual(result.export_bytes, 6 * 4 * (12 + 8 + 4))

    def test_streaming_and_retention_trade_gpu_space_for_staging(self):
        requests = (Fraction(3, 4), Fraction(1, 4), Fraction(1, 2), Fraction(1, 4))
        options = dict(intermediate=64, hidden=128, group_width=4, rhs_width=4, requests=requests)
        retain = tiny(**options, retention="retain")
        stream = tiny(**options, retention="stream")
        self.assertEqual([b.deleted_groups for b in stream.budgets], [4, 8, 12])
        total, largest = 8 * 128 * (48 + 32 + 16), 8 * 128 * 48
        self.assertEqual(retain.phases["refit"].additional_gpu["fits"], total)
        self.assertEqual(stream.phases["refit"].additional_gpu["fits"], largest)
        self.assertEqual(stream.phases["refit"].host["fit"], largest)
        self.assertEqual(retain.export_bytes, stream.export_bytes)
        self.assertEqual(retain.peak_temp_bytes, stream.export_bytes)
        self.assertEqual(stream.peak_temp_bytes, stream.export_bytes + total)
        cap = TINY["policy"]._replace(gpu_cap_bytes=stream.peak_gpu.total_gpu_bytes)
        self.assertTrue(tiny(**options, policy=cap, retention="stream").accepted)
        self.assertFalse(tiny(**options, policy=cap, retention="retain").accepted)

    def test_streamed_stack_reuses_workspace_and_reclaims_each_spool(self):
        opts = dict(policy=DESKTOP, adapter_rank=16, shifted=True, other_export_bytes=113)
        one = estimate_ajax_workspace(12288, 4096, **opts)
        stack = estimate_ajax_workspace(12288, 4096, blocks=32, **opts)
        self.assertTrue(stack.accepted)
        for name, phase in one.phases.items():
            many = stack.phases[name]
            self.assertEqual(phase.total_gpu_bytes, many.total_gpu_bytes)
            self.assertEqual(phase.host_bytes, many.host_bytes)
        self.assertEqual(stack.export_bytes, 32 * 252 * MiB + 113)
        self.assertEqual(stack.peak_temp_bytes, stack.export_bytes + 336 * MiB)
        self.assertEqual(stack.disk_written_bytes, stack.export_bytes + 32 * 336 * MiB)
        self.assertEqual(stack.peak_temp_bytes, stack.phases["export"].temp_bytes)
        short = DESKTOP._replace(temp_cap_bytes=stack.peak_temp_bytes - 1)
        declined = estimate_ajax_workspace(12288, 4096, blocks=32, **(opts | dict(policy=short)))
        self.assertEqual(declined.reasons, ("export: temporary disk cap exceeded by 1 byte",))

    def test_oversized_residents_and_impossible_dimensions_decline_without_allocation(self):
        resident = DESKTOP._replace(other_model_bytes=DESKTOP.gpu_cap_bytes + 1)
        plan = tiny(policy=resident)
        self.assertFalse(plan.accepted)
        self.assertEqual(plan.limiting_resource, "GPU process cap")
        self.assertTrue(all(not phase.accepted for phase in plan.phases.values()))
        huge = 10**30
        result = tiny(intermediate=huge, hidden=huge, blocks=huge, rows=huge)
        self.assertFalse(result.accepted)
        self.assertEqual(result.phases["calibration"].additional_gpu["moment"], 8 * huge**2)
        self.assertEqual(len(result.phases), 9)

    def test_invalid_shapes_fractions_and_options(self):
        for change in (
            dict(intermediate=7), dict(hidden=0), dict(group_width=0), dict(group_width=8),
            dict(alignment=8), dict(adapter_rank=-1), dict(rows=0), dict(blocks=0),
            dict(chunk_rows=0), dict(rhs_width=1), dict(window_size=9), dict(window_batch=0),
            dict(other_export_bytes=-1), dict(requests=()), dict(requests=(Fraction(1),)),
            dict(retention="other"),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                tiny(**change)
        for change in (dict(intermediate=True), dict(hidden=4.0), dict(requests=(0.5,)),
                       dict(shifted=1), dict(adapter_rank=False), dict(blocks=None),
                       dict(policy=None), dict(policy=DESKTOP._replace(temp_cap_bytes=True))):
            with self.subTest(change=change), self.assertRaises(TypeError):
                tiny(**change)
