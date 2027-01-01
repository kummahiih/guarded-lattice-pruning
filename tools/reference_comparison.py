"""Fixed exact comparisons. Run from the root with -m tools.reference_comparison."""

import argparse
import csv
import json
import sys
from fractions import Fraction

import guarded_lattice_pruning as glp
from guarded_lattice_pruning.network import Network

from .reference_networks import NETWORKS, network_results


SIZES = ((8, 8), (24, 8), (24, 24))
MATRIX_WINDOW = 4
CHALLENGERS = ("global", "greedy", "window", "swap")


def fixtures():
    """Use mean losses for D and the unnormalized Gram matrix for E."""
    a = ((4, 0, 5), (0, 3, 0), (5, 0, 9))
    c = ((1, 0, 1, 0), (0, 3, 0, 3), (1, 0, 3, 0), (0, 3, 0, 7))
    f = tuple(row + (0,) * 6 for row in a) + tuple(
        tuple(30 if i == j else 0 for j in range(9)) for i in range(3, 9)
    )

    def singletons(H, weights=None):
        return (weights or (1,) * len(H),), H, tuple((i,) for i in range(len(H)))

    cases = {
        "A": singletons(a),
        "B": singletons(((2, 1), (1, 2))),
        "C-": singletons(c, (1, 1, -1, 1)),
        "C+": singletons(c),
    }
    for name, inputs in NETWORKS.items():
        model, rows = Network(*inputs[:-1]), inputs[-1]
        H = model.calibration_moment(iter(rows))
        if name == "E":
            H = tuple(tuple(x * len(rows) for x in row) for row in H)
        cases[name] = singletons(H, model.consumer_weights[0])
    cases["F"] = singletons(f)
    cases["G-condition"] = singletons(tuple(row + (0,) for row in a) + ((0, 0, 0, 1),))
    cases["G-tie"] = singletons(((4, 0, 0), (0, 4, 2), (0, 2, 8)))
    return cases


def matrix_case(d, n):
    """Same two outputs and interleaving as reference-mvp/diagnostics/glp_measure.py."""
    v = tuple((3 * i + 2) % 7 - 3 for i in range(d))
    H = tuple(
        tuple((i + 1) * (i == j) + 1 + v[i] * v[j] for j in range(d))
        for i in range(d)
    )
    W = ((1,) * d, tuple((5 * i + 1) % 7 - 3 for i in range(d)))
    return W, H, tuple(tuple(range(g, d, n)) for g in range(n))


def swap_order(static, size):
    """Exchange adjacent pairs, restarting at each static window boundary."""
    order = list(static)
    for start in range(0, len(order), size):
        for i in range(start, min(start + size, len(order)) - 1, 2):
            order[i], order[i + 1] = order[i + 1], order[i]
    return tuple(order)


def _masks(order):
    return tuple(frozenset(order[:r]) for r in range(len(order) + 1))


def _ratio(value, count):
    return Fraction(value, count) if count else None


def metrics(static, candidate, baseline, losses):
    """Compare one proposal with static over all ranks, including both endpoints."""
    args = static, candidate, baseline, losses
    segment = glp.segment_guard(*args)
    two_pass = glp.two_pass_guard(*args)
    left, right = _masks(static), _masks(candidate)
    gains = tuple(b - c for b, c in zip(baseline, losses))
    distinct = {r for r in range(len(gains)) if left[r] != right[r]}
    wins = {r for r in distinct if gains[r] > 0}
    ties = {r for r in distinct if gains[r] == 0}

    # Independently prune the two-mask layers from both ends. A prefix can
    # be safe in isolation but impossible to extend to a complete safe path.
    safe = [{s, c} if g >= 0 else {s} for s, c, g in zip(left, right, gains)]
    for r in range(1, len(safe)):
        safe[r] = {m for m in safe[r] if any(p < m for p in safe[r - 1])}
    for r in reversed(range(len(safe) - 1)):
        safe[r] = {m for m in safe[r] if any(m < p for p in safe[r + 1])}
    reachable = {r for r in wins if right[r] in safe[r]}

    def selection(order):
        masks = _masks(order)
        if any(m not in layer for m, layer in zip(masks, safe)):
            raise AssertionError("guard returned an infeasible mask")
        accepted = {r for r in distinct if masks[r] == right[r]}
        selected = tuple(g if r in accepted else Fraction(0) for r, g in enumerate(gains))
        return dict(
            order=order, gains=selected, accepted=len(accepted),
            selected_wins=len(accepted & wins), selected_ties=len(accepted & ties),
            acceptance=_ratio(len(accepted), len(distinct)),
            win_selection=_ratio(len(accepted & wins), len(wins)),
            gain_per_accepted=_ratio(sum(selected), len(accepted)),
            mean_gain=_ratio(sum(selected), len(gains)),
            missed_gain=sum((gains[r] for r in wins - accepted), Fraction(0)),
        )

    best = selection(two_pass)
    if best["selected_wins"] != len(reachable):
        raise AssertionError("two-pass missed a reachable win")
    return dict(
        order=candidate, losses=losses, gains=gains, distinct=len(distinct),
        wins=len(wins), ties=len(ties), reachable_wins=len(reachable),
        win_rate=_ratio(len(wins), len(distinct)),
        reachability=_ratio(len(reachable), len(wins)),
        segment=selection(segment), two_pass=best,
    )


def _refits(inputs, order, budgets):
    W, H, groups = inputs
    return {
        r: glp.refit(W, H, tuple(i for g in order[:r] for i in groups[g]))
        for r in budgets
    }


def direct_static(inputs, budgets):
    order, scores = glp.static_order(*inputs)
    return order, scores, glp.loss_curve(*inputs, order), _refits(inputs, order, budgets)


def prepare(inputs, budgets, method, size):
    """Include proposal generation in one end-to-end two-pass preparation."""
    fallbacks = ()
    if method == "shared":
        candidate = None
    elif method == "global":
        candidate = "exact"
    elif method == "greedy":
        candidate, greedy_losses = glp.greedy_order(*inputs)
    elif method == "window":
        candidate, fallbacks = glp.window_order(*inputs, size)
    elif method == "swap":
        candidate = swap_order(glp.shared_static_order(*inputs)[0], size)
    else:
        raise ValueError(method)
    result = glp.plan(*inputs, budgets, candidate=candidate)
    if method == "greedy" and result.candidate_losses != greedy_losses:
        raise AssertionError("greedy extension and sweep losses disagree")
    return result, fallbacks


def compare(inputs, budgets, size):
    """Verify direct scores, curves and requested fits before reporting results."""
    budgets = tuple(budgets)
    _, H, groups = inputs
    static, scores, baseline, fits = direct_static(inputs, budgets)
    if (static, scores) != glp.shared_static_order(*inputs):
        raise AssertionError("static scores or order differ")
    shared, _ = prepare(inputs, budgets, "shared", size)
    if (shared.order, shared.losses, shared.fits) != (static, baseline, fits):
        raise AssertionError("direct and shared static plans differ")

    # All groups have the same size. Check the actual retained columns of
    # every path before reporting a single set of matched physical budgets.
    widths = tuple(len(fits[r][0]) for r in budgets)
    realized = tuple((len(H) - w) // len(groups[0]) for w in widths)
    if widths != tuple(len(H) - r * len(groups[0]) for r in budgets):
        raise AssertionError("wrong number of deleted groups")
    if any(fits[r][2] != baseline[r] for r in budgets):
        raise AssertionError("static fit and curve disagree")
    report = dict(
        requested=budgets, realized=realized, retained_widths=widths, window_size=size,
        static_order=static, static_losses=baseline,
    )
    for method in CHALLENGERS:
        plan, fallback_windows = prepare(inputs, budgets, method, size)
        if (plan.static_order, plan.static_losses) != (static, baseline):
            raise AssertionError("different baseline")
        candidate = plan.candidate_order
        if candidate is None:
            if method != "global" or not plan.fallback_reason:
                raise AssertionError("unexpected fallback")
            if (plan.order, plan.losses, plan.fits) != (static, baseline, fits):
                raise AssertionError("fallback differs from direct static")
            report[method] = dict(static_fallback=plan.fallback_reason)
            continue

        losses = glp.loss_curve(*inputs, candidate)
        raw_fits = _refits(inputs, candidate, budgets)
        if losses != plan.candidate_losses or any(
            len(retained) != len(fits[r][0]) or loss != losses[r]
            for r, (retained, _, loss) in raw_fits.items()
        ):
            raise AssertionError("candidate sweep or fit differs from direct")
        row = metrics(static, candidate, baseline, losses)
        if method == "global":
            row["exposed_ranks"] = tuple(map(len, plan.exposed_masks))
        if method == "window":
            row["fallback_windows"] = fallback_windows
        segment = glp.plan(*inputs, budgets, candidate=candidate, guard="segment")
        for guard, result in (("segment", segment), ("two_pass", plan)):
            expected = row[guard]
            curve = tuple(b - g for b, g in zip(baseline, expected["gains"]))
            if (result.order, result.losses) != (expected["order"], curve):
                raise AssertionError("guarded order or losses differ")
            selected = {
                r: fits[r] if set(static[:r]) == set(result.order[:r]) else raw_fits[r]
                for r in budgets
            }
            if result.fits != selected:
                raise AssertionError("guarded fits differ from direct")
        report[method] = row
    return report


def comparisons():
    for name, inputs in fixtures().items():
        budgets = range(len(inputs[2]) + 1)
        size = 2 if name.startswith("G-") else 3
        yield dict(case=name, **compare(inputs, budgets, size))
    for d, n in SIZES:
        data = compare(matrix_case(d, n), (n // 2,), MATRIX_WINDOW)
        yield dict(case=f"{d}x{n}", **data)
    yield from network_results()


def write_gains(records, stream):
    """Write the report's compact trace, omitting only shared masks and fallbacks."""
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("case", "challenger", "rank", "raw_gain", "segment_gain", "two_pass_gain"))
    for record in records:
        if "case" not in record:
            continue
        static = _masks(record["static_order"])
        for method in CHALLENGERS:
            row = record[method]
            if "static_fallback" in row:
                continue
            for r, mask in enumerate(_masks(row["order"])):
                if mask != static[r]:
                    writer.writerow((
                        record["case"], method, r, row["gains"][r],
                        row["segment"]["gains"][r], row["two_pass"]["gains"][r],
                    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gains", action="store_true", help="emit distinct-mask CSV")
    if parser.parse_args().gains:
        write_gains(comparisons(), sys.stdout)
    else:
        for record in comparisons():
            print(json.dumps(record, default=str), flush=True)
