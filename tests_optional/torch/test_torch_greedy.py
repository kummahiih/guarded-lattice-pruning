"""Run on CPU or set GLP_TEST_DEVICE to an approved CUDA device."""

import os
import unittest
from unittest.mock import patch

import torch

import guarded_lattice_pruning as glp
from guarded_lattice_pruning import _torch_greedy as greedy, torch_backend as backend
from guarded_lattice_pruning.gpu_memory import MemoryPolicy


DEVICE = torch.device(os.environ.get("GLP_TEST_DEVICE", "cpu"))
POLICY = backend.TorchPolicy(str(DEVICE), MemoryPolicy(free_gpu_bytes=1 << 30))
H_A = ((4, 0, 5), (0, 3, 0), (5, 0, 9))
H_C = ((1, 0, 1, 0), (0, 3, 0, 3), (1, 0, 3, 0), (0, 3, 0, 7))
W_E = ((1, 1, -1, 1, 1),)
H_E = (
    (6, 5, 2, 0, 0),
    (5, 16, 12, 0, 0),
    (2, 12, 16, 0, 0),
    (0, 0, 0, 24, 24),
    (0, 0, 0, 24, 32),
)


def tensor(rows):
    return torch.tensor(rows, dtype=torch.float64, device=DEVICE)


def singletons(d):
    return tuple((i,) for i in range(d))


def close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)


class TorchGreedyTests(unittest.TestCase):
    def check_extensions(self, W, H, groups=None):
        groups = singletons(len(H)) if groups is None else groups
        weights, moment = tensor(W), tensor(H)
        result = backend.greedy_order(weights, moment, groups, policy=POLICY)
        self.assertEqual(result.audit.device, DEVICE)
        self.assertTrue(torch.equal(weights, tensor(W)))
        self.assertTrue(torch.equal(moment, tensor(H)))
        self.assertCountEqual(result.order, range(len(groups)))

        # Compare every choice with total losses from independent direct refits.
        remaining = dict(enumerate(groups))
        deleted, losses = (), [0.0]
        for chosen in result.order:
            loss, winner = min(
                (glp.refit(W, H, deleted + group)[2], label)
                for label, group in remaining.items()
            )
            self.assertEqual(chosen, winner)
            deleted += remaining.pop(chosen)
            losses.append(float(loss))
        close(result.losses, tuple(losses))
        return result

    def test_a_and_both_c_signs_recompute_the_second_choice(self):
        result = self.check_extensions(((1, 1, 1),), H_A)
        self.assertEqual(result.order, (0, 1, 2))
        for sign, second in ((-1, 2), (1, 1)):
            with self.subTest(sign=sign):
                result = self.check_extensions(((1, 1, sign, 1),), H_C)
                self.assertEqual(result.order[1], second)

    def test_e_raw_greedy(self):
        result = self.check_extensions(W_E, H_E)
        self.assertEqual(result.order, (0, 3, 2, 1, 4))
        close(result.losses, (0.0, 4.0, 10.0, 335 / 16, 26.0, 124.0))

    def test_rebuild_and_guard_use_the_same_damped_moment(self):
        W, H, groups = tensor(W_E), tensor(H_E), singletons(5)
        metric = H + torch.eye(5, device=DEVICE, dtype=H.dtype)
        raw = backend.greedy_order(W, metric, groups, policy=POLICY, rebase_interval=2)
        guarded = backend.plan(W, H, groups, (2,), policy=POLICY, candidate=raw.order, damping=1)
        self.assertEqual(raw.order, (0, 3, 2, 1, 4))
        close(raw.losses, (0.0, 762 / 145, 20417 / 1595, 4612 / 187, 336 / 11, 129.0))
        close(guarded.candidate_losses, raw.losses)
        close(guarded.fits[2].optimized_loss, raw.losses[2])

    def test_multiple_outputs_with_noncontiguous_groups(self):
        W = ((1, 2, 3, 4, 5, 6), (2, 1, -1, 1, 1, 1))
        H = tuple(tuple(1 + (i + 1) * (i == j) for j in range(6)) for i in range(6))
        groups = ((4, 1), (3, 0), (2, 5))
        raw = self.check_extensions(W, H, groups)
        tiled = backend.greedy_order(
            tensor(W), tensor(H), groups, policy=POLICY._replace(rhs_width=2), rebase_interval=1,
        )
        self.assertEqual(tiled.order, raw.order)
        close(tiled.losses, raw.losses)

    def test_zero_weight_column_can_still_predict_a_deleted_column(self):
        H = ((2, 1, 0, 0), (1, 2, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
        result = self.check_extensions(((1, 0, 1, 2),), H, ((1, 3), (2, 0)))
        close(result.losses, (0.0, 2.5, 7.0))

    def test_true_ties_use_original_group_ids(self):
        H = tuple(tuple(int(i == j) for j in range(4)) for i in range(4))
        result = self.check_extensions(((1,) * 4,), H, singletons(4)[::-1])
        self.assertEqual(result.order, (0, 1, 2, 3))
        self.assertEqual(result.audit.uncertain_ranks, (1, 2, 3))

    def test_uncertain_minimum_after_update_is_rechecked_and_reported(self):
        W = tensor(((1 + 2.0**-49, 1, 0),))
        H = torch.eye(3, device=DEVICE, dtype=W.dtype)
        result = backend.greedy_order(W, H, singletons(3), policy=POLICY)
        self.assertEqual(result.order, (2, 0, 1))
        self.assertEqual(result.audit.uncertain_ranks, (2,))
        self.assertEqual(result.audit.rebases, {2: "uncertain minimum"})
        self.assertGreater(result.audit.relative_tolerance, 2.0**-48)

    def test_one_joint_group_and_zero_layer(self):
        H = ((2, 1), (1, 2))
        one = self.check_extensions(((1, 1),), H, ((1, 0),))
        close(one.losses, (0.0, 6.0))
        zero = self.check_extensions(((0, 0), (0, 0)), H)
        self.assertEqual(zero.losses, (0.0, 0.0, 0.0))
        self.assertEqual(zero.audit.max_relative_drift, 0.0)

    def test_rebuild_each_step_matches_block_updates(self):
        args = tensor(W_E), tensor(H_E), singletons(5)
        updated = backend.greedy_order(*args, policy=POLICY)
        fresh = backend.greedy_order(*args, policy=POLICY, rebase_interval=1)
        self.assertEqual(fresh.order, updated.order)
        close(fresh.losses, updated.losses)
        self.assertFalse(updated.audit.rebases)
        self.assertEqual(fresh.audit.rebases, dict.fromkeys(range(2, 6), "scheduled"))
        for result in (fresh, updated):
            self.assertLess(result.audit.max_relative_drift, 1e-11)

    def test_bad_update_pivot_forces_one_rebuild_from_original_inputs(self):
        cholesky = torch.linalg.cholesky_ex
        injected = False

        def fail_once(matrix, **kwargs):
            nonlocal injected
            lower, info = cholesky(matrix, **kwargs)
            if not injected and matrix.shape == (1, 1, 1):
                injected = True  # First selected block, after five joint scores.
                info.fill_(1)
            return lower, info

        with patch.object(torch.linalg, "cholesky_ex", fail_once):
            result = self.check_extensions(W_E, H_E)
        self.assertTrue(injected)
        self.assertEqual(result.audit.rebases, {2: "failed update or precision block"})
        self.assertEqual(result.audit.evaluations, 15 + 4)

    def test_failed_fresh_batch_returns_no_partial_candidate(self):
        original = backend._joint_scores

        def corrupt(blocks, *args):
            scores = original(blocks, *args)
            if len(blocks) == 4:
                scores[-1].fill_(float("nan"))
            return scores

        with (
            patch.object(backend, "_joint_scores", corrupt),
            patch.object(backend, "sweep_losses") as sweep,
            self.assertRaisesRegex(ValueError, "fresh greedy scores at rank 2"),
        ):
            backend.greedy_order(tensor(W_E), tensor(H_E), singletons(5), policy=POLICY)
        sweep.assert_not_called()

    def test_large_output_cannot_hide_a_failed_smaller_refit(self):
        W = tensor(((1e16, 0, 0), (0, 1, 0), (0, 0, 0)))
        H = torch.eye(3, device=DEVICE, dtype=W.dtype)
        originals = W.clone(), H.clone()
        groups = singletons(3)
        result = backend.greedy_order(W, H, groups, policy=POLICY, rebase_interval=1)
        self.assertEqual(result.order, (2, 1, 0))
        close(result.losses, (0.0, 0.0, 1.0, float(10**32 + 1)))

        solve = backend._solve

        def drop_small_output(factor, rhs):
            solution = solve(factor, rhs)
            if rhs.shape == (2, 3):  # Two survivors, three outputs at rank two.
                solution[:, 1].zero_()
            return solution

        with (
            patch.object(backend, "_solve", drop_small_output),
            self.assertRaisesRegex(ValueError, "fresh greedy scores at rank 2"),
        ):
            backend.greedy_order(W, H, groups, policy=POLICY, rebase_interval=1)
        self.assertTrue(torch.equal(W, originals[0]))
        self.assertTrue(torch.equal(H, originals[1]))

    def test_score_batches_and_reads_per_decision(self):
        original = greedy._scores
        read = backend._read
        transfers = []

        def observe(tensor):
            scores = read(tensor)
            transfers.append(scores)
            return scores

        def checked(*args):
            with patch.object(backend, "_read", observe):
                return original(*args)

        with (
            patch.object(greedy, "_scores", checked),
            patch.object(backend, "_joint_scores", wraps=backend._joint_scores) as joint,
            patch.object(backend, "refit") as refit,
        ):
            result = backend.greedy_order(
                tensor(W_E), tensor(H_E), singletons(5), policy=POLICY._replace(rhs_width=2),
            )
        self.assertEqual(result.audit.decisions, 5)
        self.assertEqual(result.audit.evaluations, 15)
        self.assertEqual(list(map(len, transfers)), [5, 4, 3, 2, 1])
        live = list(range(5))
        for r, scores in enumerate(transfers):
            for label, score in zip(live, scores, strict=True):
                direct = glp.refit(W_E, H_E, result.order[:r] + (label,))[2]
                close(result.losses[r] + score, float(direct))
            live.remove(result.order[r])
        self.assertEqual([len(c.args[0]) for c in joint.call_args_list], [2, 2, 1, 2, 2, 2, 1, 2, 1])
        refit.assert_not_called()

    def test_only_the_original_sweep_supplies_losses_even_with_drift(self):
        original = backend._joint_scores

        def perturb_last(blocks, *args):
            scores = original(blocks, *args)
            return scores + 1 if len(blocks) == 1 else scores

        W, H = tensor(W_E), tensor(H_E)
        with (
            patch.object(backend, "_joint_scores", perturb_last),
            patch.object(backend, "sweep_losses", wraps=backend.sweep_losses) as sweep,
        ):
            result = backend.greedy_order(W, H, singletons(5), policy=POLICY)
        sweep.assert_called_once()
        self.assertIs(sweep.call_args.args[0], W)
        self.assertIs(sweep.call_args.args[1], H)
        self.assertEqual(sweep.call_args.args[3], result.order)
        close(result.losses[-1], 124.0)
        close(result.audit.max_relative_drift, 1 / 125)

    def test_step_and_memory_limits_precede_all_dense_solves(self):
        args = tensor(W_E), tensor(H_E), singletons(5)
        low = POLICY.memory._replace(host_cap_bytes=1, gpu_cap_bytes=1)
        with patch.object(backend, "_checked_factor") as factor:
            with self.assertRaisesRegex(ValueError, "max_steps"):
                backend.greedy_order(*args, policy=POLICY, max_steps=4)
            with self.assertRaises(MemoryError):
                backend.greedy_order(*args, policy=POLICY._replace(memory=low))
            for name in ("max_steps", "rebase_interval"):
                for bad, error in ((0, ValueError), (True, TypeError), (1.5, TypeError)):
                    with self.subTest(name=name, bad=bad), self.assertRaises(error):
                        backend.greedy_order(*args, policy=POLICY, **{name: bad})
        factor.assert_not_called()

    def test_invalid_layers_and_partitions(self):
        W, H, groups = tensor(((1, 1, 1),)), tensor(H_A), singletons(3)
        for w, h, g in (
            (W.float(), H, groups), (W, H.tril(), groups), (W, -H, groups),
            (W * float("inf"), H, groups), (W, H, ((0,), (0,), (2,))),
        ):
            with self.assertRaises(ValueError):
                backend.greedy_order(w, h, g, policy=POLICY)

    def test_both_guards_accept_e_and_veto_a_dead_end(self):
        # Replacing E's last block leaves no safe triple reachable from the greedy pair.
        four = tuple(row[:4] for row in H_E[:3]) + ((0, 0, 0, 7),)
        for W, H, accepted in ((W_E, H_E, True), (((1, 1, -1, 1),), four, False)):
            groups = singletons(len(H))
            args = tensor(W), tensor(H), groups
            raw = backend.greedy_order(*args, policy=POLICY)
            for guard in ("segment", "two_pass"):
                with self.subTest(guard=guard, accepted=accepted):
                    result = backend.plan(*args, (2,), policy=POLICY, candidate=raw.order, guard=guard)
                    self.assertIsNone(result.fallback_reason)
                    self.assertEqual(result.candidate_order, raw.order)
                    close(result.candidate_losses, raw.losses)
                    self.assertNotEqual(raw.order, result.static_order)
                    self.assertEqual(result.order, raw.order if accepted else result.static_order)
                    close(result.fits[2].optimized_loss, 10.0 if accepted else 79 / 4)
                    for loss, baseline in zip(result.losses, result.static_losses, strict=True):
                        self.assertLessEqual(loss, baseline)
