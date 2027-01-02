import subprocess
import sys
import unittest
from pathlib import Path

from guarded_lattice_pruning.gpu_memory import MemoryPolicy, estimate_workspace


MiB = 1 << 20
GiB = 1 << 30
DESKTOP = MemoryPolicy(free_gpu_bytes=12 * GiB, device_reserve_bytes=2 * GiB)


class WorkspaceTests(unittest.TestCase):
    def test_exact_import_without_site_packages(self):
        subprocess.run(
            [sys.executable, "-B", "-E", "-S", "-c",
             "import sys, guarded_lattice_pruning\n"
             "assert 'torch' not in sys.modules\n"
             "assert 'guarded_lattice_pruning.torch_backend' not in sys.modules"],
            cwd=Path(__file__).resolve().parents[1] / "src",
            check=True,
        )

    def test_cpu_moment_uses_only_host_buffers(self):
        # 32 bytes for H, 5 for caller workspace, 41 for each working row.
        policy = MemoryPolicy(
            free_gpu_bytes=0, gpu_cap_bytes=0, host_workspace_bytes=5, host_cap_bytes=119,
        )
        plan = estimate_workspace("moment", 2, 1, policy=policy, device="cpu")
        self.assertTrue(plan.accepted)
        self.assertEqual(plan.chunk_rows, 2)
        self.assertEqual(plan.host_bytes, 119)
        self.assertEqual(plan.host["moment"], 32)
        self.assertEqual(plan.total_gpu_bytes, 0)
        short = policy._replace(host_cap_bytes=77)
        plan = estimate_workspace("moment", 2, 1, policy=short, device="cpu")
        self.assertEqual(plan.reasons, ("host cap exceeded by 1 byte",))

    def test_cpu_refit_sizes_output_tiles_against_ram(self):
        # H, gathered H, factor, W, indices, compact fit and workspace
        # take 3*128 + 96 + 32 + 72 + 5 = 589 bytes. Each RHS takes 96.
        policy = MemoryPolicy(
            free_gpu_bytes=0, gpu_cap_bytes=0, host_workspace_bytes=5, host_cap_bytes=781,
        )
        options = dict(device="cpu", resident_inputs=("moment", "weights"), budgets=(1,))
        plan = estimate_workspace("refit", 4, 3, policy=policy, **options)
        self.assertTrue(plan.accepted)
        self.assertEqual(plan.rhs_width, 2)
        self.assertEqual(plan.host_bytes, 781)
        self.assertEqual(plan.host["fits"], 72)
        self.assertEqual(plan.total_gpu_bytes, 0)
        cold = estimate_workspace("refit", 4, 3, policy=policy, device="cpu", budgets=(1,))
        self.assertEqual(cold.host, plan.host)
        short = policy._replace(host_cap_bytes=684)
        rejected = estimate_workspace("refit", 4, 3, policy=short, **options)
        self.assertEqual(rejected.reasons, ("host cap exceeded by 1 byte",))

    def test_cpu_refit_streams_without_a_second_host_copy(self):
        policy = MemoryPolicy(free_gpu_bytes=0, host_cap_bytes=680, temp_cap_bytes=120)
        plan = estimate_workspace(
            "refit", 4, 3, policy=policy, device="cpu", retention="stream", budgets=(1, 2),
        )
        self.assertTrue(plan.accepted)
        self.assertEqual(plan.host_bytes, 680)
        self.assertEqual(plan.rhs_width, 1)
        self.assertEqual(plan.temp_bytes, 72 + 48)
        self.assertEqual(plan.total_gpu_bytes, 0)

    def test_desktop_tensor_sizes(self):
        for precision, divisor in (("fp64", 1), ("fp32", 2)):
            with self.subTest(precision=precision):
                moment = estimate_workspace(
                    "moment", 12288, 4096, policy=DESKTOP, precision=precision,
                    rows=10000, chunk_rows=256,
                )
                curve = estimate_workspace(
                    "curve", 12288, 4096, policy=DESKTOP, precision=precision,
                    rhs_width=4096,
                )
                self.assertTrue(moment.accepted and curve.accepted)
                self.assertEqual(moment.host["activations"], 24 * MiB // divisor)
                self.assertEqual(moment.additional_gpu["activations"], 24 * MiB // divisor)
                gpu = curve.additional_gpu
                squares = ("moment", "gathered_moment", "factor")
                weights = ("weights", "gathered_weights")
                for name in squares:
                    self.assertEqual(gpu[name], 1152 * MiB // divisor)
                for name in weights + ("transformed",):
                    self.assertEqual(gpu[name], 384 * MiB // divisor)
                subtotal = sum(gpu[k] for k in squares + weights)
                self.assertEqual(subtotal, 4224 * MiB // divisor)
                self.assertGreater(curve.total_gpu_bytes, subtotal)
                self.assertEqual(gpu["indices"], 12288 * 8)

    def test_exact_fit_and_one_byte_shortfalls(self):
        # GPU needs 32 for H, 16 each for input and selected rows,
        # 9 for mask and index, and 10 for additional workspace.
        policy = MemoryPolicy(
            free_gpu_bytes=96, device_reserve_bytes=13, gpu_cap_bytes=203,
            other_model_bytes=100, context_bytes=20, allocator_bytes=7, solver_bytes=3,
            host_workspace_bytes=4, host_cap_bytes=21, temp_workspace_bytes=2,
            temp_cap_bytes=2,
        )
        plan = estimate_workspace("moment", 2, 1, rows=1, policy=policy)
        self.assertTrue(plan.accepted)
        self.assertEqual(plan.chunk_rows, 1)
        self.assertEqual(plan.additional_gpu_bytes, 83)
        self.assertEqual(plan.total_gpu_bytes, 203)
        self.assertEqual(plan.host_bytes, 21)
        self.assertEqual(plan.temp_bytes, 2)
        for field, reason in (
            ("gpu_cap_bytes", "GPU process cap"),
            ("free_gpu_bytes", "device free after reserve"),
            ("host_cap_bytes", "host cap"),
            ("temp_cap_bytes", "temporary disk cap"),
        ):
            with self.subTest(field=field):
                short = policy._replace(**{field: getattr(policy, field) - 1})
                result = estimate_workspace("moment", 2, 1, rows=1, policy=short)
                self.assertFalse(result.accepted)
                self.assertEqual(len(result.reasons), 1)
                self.assertIn(reason, result.reasons[0])
                self.assertIn("by 1 ", result.reasons[0])

    def test_resident_tensors_count_once_and_only_against_process_cap(self):
        # H and W for a 4-input 2-output layer are already on device.
        # The remaining factor, indices, scores and one RHS take 128+32+32+112.
        limits = MemoryPolicy(free_gpu_bytes=304, gpu_cap_bytes=496)
        warm = estimate_workspace(
            "scores", 4, 2, resident_inputs=("moment", "weights"), policy=limits,
        )
        self.assertTrue(warm.accepted)
        self.assertEqual(warm.rhs_width, 1)
        self.assertEqual(warm.total_gpu_bytes, 496)
        self.assertEqual(warm.additional_gpu_bytes, 304)
        self.assertTrue(warm.resident_gpu.keys().isdisjoint(warm.additional_gpu))
        cold = estimate_workspace("scores", 4, 2, policy=limits)
        self.assertEqual(cold.total_gpu_bytes, warm.total_gpu_bytes)
        self.assertEqual(cold.reasons, ("device free after reserve exceeded by 192 bytes",))

    def test_residency_and_workspace_can_rule_out_a_factor(self):
        limits = DESKTOP._replace(gpu_cap_bytes=300 * MiB)
        bare = estimate_workspace("scores", 4096, 2, policy=limits)
        self.assertTrue(bare.accepted)
        self.assertEqual(bare.additional_gpu["factor"], 128 * MiB)
        busy = limits._replace(other_model_bytes=32 * MiB, solver_bytes=16 * MiB)
        result = estimate_workspace("scores", 4096, 2, policy=busy)
        self.assertFalse(result.accepted)
        self.assertEqual(result.rhs_width, 1)
        self.assertGreater(result.total_gpu_bytes, busy.gpu_cap_bytes)

    def test_shrinking_cannot_make_the_fixed_factor_fit(self):
        policy = MemoryPolicy(free_gpu_bytes=128 * MiB - 1)
        plan = estimate_workspace(
            "scores", 4096, 2, policy=policy, resident_inputs=("moment", "weights"),
        )
        self.assertFalse(plan.accepted)
        self.assertEqual(plan.rhs_width, 1)
        self.assertGreater(plan.additional_gpu["factor"], policy.free_gpu_bytes)
        self.assertLess(plan.total_gpu_bytes, policy.gpu_cap_bytes)

    def test_no_device_space_even_at_minimum_tile(self):
        for free in (0, 9, 10):
            with self.subTest(free=free):
                policy = MemoryPolicy(free_gpu_bytes=free, device_reserve_bytes=10)
                plan = estimate_workspace("moment", 1, 1, policy=policy)
                self.assertEqual(plan.chunk_rows, 1)
                self.assertFalse(plan.accepted)
                self.assertIn("device free", plan.reasons[0])

    def test_activation_storage_is_bounded_by_chunk(self):
        small = estimate_workspace("moment", 4, 2, policy=DESKTOP, rows=17, chunk_rows=8)
        large = estimate_workspace("moment", 4, 2, policy=DESKTOP, rows=10**30, chunk_rows=8)
        self.assertEqual(small.chunk_rows, 8)
        self.assertEqual(small.host, large.host)
        self.assertEqual(small.additional_gpu, large.additional_gpu)
        self.assertEqual(small.temp_bytes, large.temp_bytes)
        self.assertEqual(small.additional_gpu["valid_rows"], 8 * 4 * 8)

    def test_chunk_shrinks_to_tighter_host_or_device_limit(self):
        # 33 host and 73 device bytes per row, plus a fixed 128-byte moment.
        for host, free, expected in ((99, 500, 3), (200, 128 + 2 * 73, 2)):
            with self.subTest(host=host, free=free):
                policy = MemoryPolicy(free_gpu_bytes=free, host_cap_bytes=host)
                plan = estimate_workspace("moment", 4, 2, policy=policy, chunk_rows=10)
                self.assertTrue(plan.accepted)
                self.assertEqual(plan.chunk_rows, expected)
                self.assertEqual(plan.host_bytes, 33 * expected)
                self.assertEqual(plan.additional_gpu_bytes, 128 + 73 * expected)

    def test_score_tiles_must_leave_groups_whole(self):
        # 1312 fixed bytes and 208 per column. Five columns would split a pair.
        for capacity, expected, accepted in ((5, 4, True), (2, 2, True), (1, 2, False)):
            with self.subTest(capacity=capacity):
                policy = MemoryPolicy(free_gpu_bytes=1312 + capacity * 208)
                plan = estimate_workspace(
                    "scores", 8, 3, policy=policy, group_width=2, rhs_width=8,
                )
                self.assertEqual(plan.accepted, accepted)
                self.assertEqual(plan.rhs_width, expected)
                self.assertEqual(plan.additional_gpu["blocks"], expected * 2 * 8)
                self.assertEqual(plan.additional_gpu["identity"], expected * 8 * 8)
                self.assertEqual(plan.additional_gpu_bytes, 1312 + expected * 208)
                self.assertEqual(plan.host["scores"], 4 * 8)

    def test_cpu_scores_charge_inputs_and_scores_once_and_shrink_to_whole_groups(self):
        # Five columns fit in RAM but only four form whole pairs.
        policy = MemoryPolicy(free_gpu_bytes=0, gpu_cap_bytes=0, host_cap_bytes=1312 + 5 * 208)
        options = dict(device="cpu", group_width=2, rhs_width=8)
        plan = estimate_workspace(
            "scores", 8, 3, policy=policy, resident_inputs=("moment", "weights"), **options,
        )
        self.assertTrue(plan.accepted)
        self.assertEqual(plan.rhs_width, 4)
        self.assertEqual(plan.host_bytes, 1312 + 4 * 208)
        self.assertEqual(plan.host["scores"], 4 * 8)
        self.assertEqual(plan.total_gpu_bytes, 0)
        cold = estimate_workspace("scores", 8, 3, policy=policy, **options)
        self.assertEqual(cold.host, plan.host)
        short = policy._replace(host_cap_bytes=1312 + 2 * 208 - 1)
        rejected = estimate_workspace("scores", 8, 3, policy=short, **options)
        self.assertEqual(rejected.reasons, ("host cap exceeded by 1 byte",))

    def test_single_group_scores_tile_output_rows_without_precision_blocks(self):
        # H, factor, weights, indices and one score take 1288 bytes.
        # Two row buffers of 64 bytes each fit for two output rows.
        limit = 1288 + 2 * 128
        policy = MemoryPolicy(free_gpu_bytes=limit, host_cap_bytes=limit)
        for device in ("cpu", "cuda"):
            with self.subTest(device=device):
                plan = estimate_workspace(
                    "scores", 8, 3, policy=policy, device=device, group_width=8, rhs_width=3,
                )
                self.assertTrue(plan.accepted)
                self.assertEqual(plan.rhs_width, 2)
                self.assertEqual(plan.host["scores"], 8)
                buffers = plan.host if device == "cpu" else plan.additional_gpu
                self.assertEqual(sum(buffers.values()), limit)
                self.assertEqual(buffers["transformed"], 2 * 64)
                self.assertNotIn("identity", buffers)
                self.assertNotIn("blocks", buffers)

    def test_greedy_dense_rebuild_and_joint_tile_charge_inputs_once(self):
        # Six squares, five weight matrices, two index vectors and four
        # scores, including the original H and W. Each tile column adds two
        # block columns and two weight columns. Only whole pairs fit.
        fixed = (6 * 64 + 5 * 24 + 2 * 8 + 4) * 8
        resident, unit = (64 + 24) * 8, (2 * 2 + 2 * 3) * 8
        for device in ("cpu", "cuda"):
            for room, expected in ((8 * unit, 8), (4 * unit - 1, 2), (2 * unit - 1, 2)):
                with self.subTest(device=device, room=room):
                    policy = MemoryPolicy(
                        free_gpu_bytes=fixed - resident + room,
                        host_cap_bytes=fixed + room if device == "cpu" else (8 + 4) * 8,
                    )
                    plan = estimate_workspace(
                        "greedy", 8, 3, device=device, policy=policy,
                        group_width=2, resident_inputs=("moment", "weights"),
                    )
                    self.assertEqual(plan.rhs_width, expected)
                    self.assertEqual(plan.accepted, room >= 2 * unit)
                    if not plan.accepted:
                        self.assertIn("by 1 byte", plan.reasons[0])
                    if device == "cpu":
                        self.assertEqual(plan.total_gpu_bytes, 0)
                        self.assertEqual(plan.host_bytes, fixed + expected * unit)
                    else:
                        self.assertEqual(plan.host_bytes, (8 + 4) * 8)
                        self.assertEqual(plan.additional_gpu_bytes, fixed - resident + expected * unit)
                        self.assertEqual(plan.additional_gpu["precision"], 8 * 64)
                        self.assertEqual(plan.additional_gpu["blocks"], expected * 2 * 8)

    def test_greedy_cannot_tile_away_dense_precision(self):
        policy = DESKTOP._replace(gpu_cap_bytes=300 * MiB)
        static = estimate_workspace("scores", 4096, 2, policy=policy)
        greedy = estimate_workspace("greedy", 4096, 2, policy=policy)
        self.assertTrue(static.accepted)
        self.assertFalse(greedy.accepted)
        self.assertEqual(greedy.rhs_width, 1)
        self.assertEqual(greedy.additional_gpu["precision"], 128 * MiB)
        self.assertIn("GPU process cap", greedy.reasons[0])

    def test_windows_batch_cap_uses_only_one_local_rank(self):
        # Two complete windows of eight, then three groups on their own.
        for groups, size, expected in ((19, 8, 2 * 70), (3, 8, 3), (19, 1, 19)):
            with self.subTest(groups=groups, size=size):
                plan = estimate_workspace(
                    "windows", groups, 2, policy=DESKTOP, window_size=size, rhs_width=1000,
                )
                self.assertTrue(plan.accepted)
                self.assertEqual(plan.rhs_width, expected)
                side = min(groups, size)
                self.assertEqual(plan.additional_gpu["subset_factors"], 8 * expected * side**2)
        capped = estimate_workspace("windows", 19, 2, policy=DESKTOP, window_size=8, rhs_width=5)
        self.assertEqual(capped.rhs_width, 5)
        self.assertEqual(capped.additional_gpu["rank_costs"], 5 * 70 * 8)

    def test_windows_tile_fits_cpu_or_cuda_and_charges_resident_inputs_once(self):
        # Six pairs. H, gathered H, factor, weights, two permutations, log
        # norms and summaries use 4128 bytes. One tile slot uses four 6x6
        # blocks, 21 int64 indices, 3 costs and 38 reduction elements.
        fixed, unit = 4128, (4 * 36 + 21 + 3 + 38) * 8
        resident = (12 * 12 + 12 * 2) * 8
        options = dict(group_width=2, window_size=3, resident_inputs=("moment", "weights"))
        for device in ("cpu", "cuda"):
            for count, shortfall in ((2, 0), (2, 1), (1, 1)):
                with self.subTest(device=device, count=count, shortfall=shortfall):
                    limit = fixed + unit * count - shortfall
                    policy = MemoryPolicy(
                        free_gpu_bytes=limit - resident,
                        host_cap_bytes=limit if device == "cpu" else 384,
                    )
                    plan = estimate_workspace("windows", 12, 2, device=device, policy=policy, **options)
                    self.assertEqual(plan.accepted, limit >= fixed + unit)
                    self.assertEqual(plan.rhs_width, max(1, count - shortfall))
                    used = plan.host_bytes if device == "cpu" else plan.total_gpu_bytes
                    self.assertEqual(used, fixed + unit * plan.rhs_width)
                    if not plan.accepted:
                        self.assertIn("by 1 byte", plan.reasons[0])
                    if device == "cpu":
                        self.assertEqual(plan.total_gpu_bytes, 0)
                    else:
                        self.assertEqual(plan.additional_gpu_bytes, used - resident)
                        self.assertEqual(plan.host_bytes, (12 + 12 + 4 * 6) * 8)

    def test_curve_tiles_output_rows(self):
        for free, expected in ((10000, 6), (872, 3), (871, 2)):
            with self.subTest(free=free):
                policy = MemoryPolicy(free_gpu_bytes=free)
                result = estimate_workspace("curve", 4, 6, policy=policy)
                self.assertTrue(result.accepted)
                self.assertEqual(result.rhs_width, expected)
                self.assertEqual(result.additional_gpu_bytes, 680 + 64 * expected)
                self.assertEqual(result.host["losses"], 5 * 8)

    def test_cpu_curve_accounts_for_grouped_losses_and_both_tile_buffers(self):
        # Three squares, W, indices, energies and three losses take 664 bytes.
        # Each output row needs 32 bytes each for W' and W' @ L.
        policy = MemoryPolicy(
            free_gpu_bytes=0, gpu_cap_bytes=0, host_workspace_bytes=5, host_cap_bytes=797,
        )
        options = dict(device="cpu", group_width=2)
        plan = estimate_workspace(
            "curve", 4, 6, policy=policy, resident_inputs=("moment", "weights"), **options,
        )
        self.assertTrue(plan.accepted)
        self.assertEqual(plan.rhs_width, 2)
        self.assertEqual(plan.total_gpu_bytes, 0)
        self.assertEqual(plan.host_bytes, 664 + 5 + 2 * 64)
        self.assertEqual(plan.host["energies"], 4 * 8)
        self.assertEqual(plan.host["losses"], 3 * 8)
        self.assertEqual(plan.host["gathered_weights"], 2 * 32)
        self.assertEqual(plan.host["transformed"], 2 * 32)
        cold = estimate_workspace("curve", 4, 6, policy=policy, **options)
        self.assertEqual(cold.host, plan.host)
        short = policy._replace(host_cap_bytes=664 + 5 + 64 - 1)
        rejected = estimate_workspace("curve", 4, 6, policy=short, **options)
        self.assertEqual(rejected.reasons, ("host cap exceeded by 1 byte",))

    def test_cuda_curve_only_stages_indices_and_grouped_losses(self):
        # Resident H and W use 320 bytes. Fixed workspace uses another 344.
        policy = MemoryPolicy(free_gpu_bytes=344 + 3 * 64, host_cap_bytes=32 + 24)
        options = dict(group_width=2, resident_inputs=("moment", "weights"))
        plan = estimate_workspace("curve", 4, 6, policy=policy, **options)
        self.assertTrue(plan.accepted)
        self.assertEqual(plan.rhs_width, 3)
        self.assertEqual(plan.total_gpu_bytes, 664 + 3 * 64)
        self.assertEqual(plan.host_bytes, 32 + 24)
        self.assertEqual(plan.host["losses"], plan.additional_gpu["losses"])
        short = policy._replace(host_cap_bytes=32 + 24 - 1)
        rejected = estimate_workspace("curve", 4, 6, policy=short, **options)
        self.assertEqual(rejected.reasons, ("host cap exceeded by 1 byte",))

    def test_distinct_compact_fits_retained_or_streamed(self):
        # Three pairs and three outputs. Distinct matrices need 144, 96, 48, 0 bytes.
        limits = DESKTOP._replace(gpu_cap_bytes=1344, host_cap_bytes=192, temp_cap_bytes=288)
        options = dict(group_width=2, budgets=[2, 1, 3, 0, 1, 0])
        retained = estimate_workspace("refit", 6, 3, policy=limits, **options)
        self.assertEqual(retained.budgets, (0, 1, 2, 3))
        self.assertEqual(retained.additional_gpu["fits"], 288)
        self.assertEqual(retained.temp_bytes, 0)
        self.assertFalse(retained.accepted)
        streamed = estimate_workspace(
            "refit", 6, 3, policy=limits, retention="stream", **options,
        )
        self.assertTrue(streamed.accepted)
        self.assertEqual(streamed.rhs_width, 1)
        self.assertEqual(streamed.additional_gpu["fits"], 144)
        self.assertEqual(streamed.host_bytes, 192)
        self.assertEqual(streamed.temp_bytes, 288)
        sparse = estimate_workspace(
            "refit", 6, 3, policy=limits, group_width=2, budgets=iter((2, 1, 2)),
            retention="stream",
        )
        self.assertEqual(sparse.additional_gpu["fits"], 96)
        self.assertEqual(sparse.temp_bytes, 144)

    def test_fixed_storage_failure_reports_minimum_tile(self):
        limits = DESKTOP._replace(host_cap_bytes=191, temp_cap_bytes=287)
        plan = estimate_workspace(
            "refit", 6, 3, policy=limits, group_width=2, budgets=range(4),
            retention="stream",
        )
        self.assertFalse(plan.accepted)
        self.assertEqual(plan.rhs_width, 1)
        self.assertEqual(len(plan.reasons), 2)
        self.assertIn("host", plan.reasons[0])
        self.assertIn("disk", plan.reasons[1])

    def test_no_exports_and_complete_deletion_need_no_coefficients(self):
        for budgets in ((), (3, 3)):
            for mode in ("retain", "stream"):
                with self.subTest(budgets=budgets, mode=mode):
                    plan = estimate_workspace(
                        "refit", 6, 3, policy=DESKTOP, group_width=2,
                        budgets=iter(budgets), retention=mode,
                    )
                    self.assertEqual(plan.additional_gpu["fits"], 0)
                    self.assertEqual(plan.temp_bytes, 0)

    def test_impossible_shape_requires_no_tensor_or_group_allocation(self):
        d = 10**30
        result = estimate_workspace("scores", d, d, policy=DESKTOP, rhs_width=d)
        self.assertFalse(result.accepted)
        self.assertEqual(result.rhs_width, 1)
        self.assertEqual(result.additional_gpu["factor"], 8 * d * d)

    def test_invalid_dimensions_and_options(self):
        params = dict(stage="refit", inputs=4, outputs=2, policy=DESKTOP)
        for changes in (
            dict(inputs=0), dict(outputs=-1), dict(group_width=0), dict(group_width=3),
            dict(rows=0), dict(chunk_rows=-1), dict(rhs_width=0), dict(precision="fp16"),
            dict(stage="other"), dict(retention="other"), dict(budgets=(-1,)),
            dict(budgets=(5,)), dict(resident_inputs=("weights", "weights")),
            dict(stage="moment", resident_inputs=("moment",)),
            dict(stage="scores", group_width=2, rhs_width=1),
            dict(stage="greedy", group_width=4, rhs_width=3),
            dict(stage="greedy", budgets=(1,)), dict(stage="greedy", window_size=2),
            dict(stage="windows", window_size=0), dict(stage="windows", window_size=9),
            dict(stage="windows", window_size=1, budgets=(1,)), dict(window_size=3),
            dict(stage="curve", budgets=(1,)),
            dict(stage="moment", device="auto"), dict(stage="curve", device="cuda:0"),
            dict(stage="scores", device="cpu", group_width=2, rhs_width=1),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                estimate_workspace(**(params | changes))
        for changes in (
            dict(inputs=True), dict(outputs=2.0), dict(budgets=(1, True)), dict(policy=None),
            dict(stage="windows"), dict(stage="windows", window_size=True),
            dict(stage="windows", window_size=1.0),
        ):
            with self.subTest(changes=changes), self.assertRaises(TypeError):
                estimate_workspace(**(params | changes))

    def test_invalid_byte_counts(self):
        for name in DESKTOP._fields:
            for value, error in ((-1, ValueError), (False, TypeError), (0.5, TypeError)):
                with self.subTest(field=name, value=value), self.assertRaises(error):
                    policy = DESKTOP._replace(**{name: value})
                    estimate_workspace("moment", 4, 2, policy=policy)
