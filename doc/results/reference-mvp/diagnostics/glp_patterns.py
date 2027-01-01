"""Exhaustive black-box guard checks for GLP. Run with PYTHONPATH=src.

The published test covers n=1..5, all relative input permutations and all
loss comparisons at unequal masks. This oracle also enumerates every possible
OUTPUT permutation. No GLP helpers, prefix-position scans or recurrence.
"""
from itertools import permutations, product

from guarded_lattice_pruning import segment_guard, two_pass_guard


def prefixes(order):
    """Integer bit masks of deleted labels, including both endpoints."""
    return tuple(sum(1 << x for x in order[:i]) for i in range(len(order) + 1))


def legal_paths(outputs, left, right, segments):
    """For each valid path, record ranks at which it uses a distinct candidate."""
    paths, whole = {}, {}
    for order, masks in outputs.items():
        if any(m != a and m != b for m, a, b in zip(masks, left, right)):
            continue
        selected = frozenset(i for i, mask in enumerate(masks) if mask != left[i])
        paths[order] = selected
        if all(run <= selected or run.isdisjoint(selected) for run in segments):
            whole[order] = selected
    return paths, whole


def check(guard, args, oracle, tied):
    # The union requests a candidate at every feasible rank, including ties.
    safe = {order: selected for order, selected in oracle.items()
            if all(args[3][i] <= args[2][i] for i in selected)}
    expected = frozenset().union(*safe.values())
    result = guard(*args)
    if result not in safe or safe[result] != expected:
        raise AssertionError((guard.__name__, args, result, safe))
    return expected, len(expected & tied)


def test_size(n):
    baseline = tuple(range(n))
    outputs = {order: prefixes(order) for order in permutations(baseline)}
    left = outputs[baseline]
    reference = tuple(3 * i for i in range(n + 1))
    cases = gains = extra = feasible_ties = 0
    for candidate, right in outputs.items():
        common = [i for i in range(n + 1) if left[i] == right[i]]
        segments = [frozenset(range(a + 1, b)) for a, b in zip(common, common[1:])]
        paths, whole = legal_paths(outputs, left, right, segments)
        ranks = [i for i in range(n + 1) if i not in common]
        for signs in product((-1, 0, 1), repeat=len(ranks)):
            offsets = dict(zip(ranks, signs))
            challenger = tuple(loss + offsets.get(i, 0) for i, loss in enumerate(reference))
            wins = {i for i in ranks if offsets[i] < 0}
            ties = {i for i in ranks if offsets[i] == 0}
            args = baseline, candidate, reference, challenger
            selected, tie_count = check(two_pass_guard, args, paths, ties)
            splice, _ = check(segment_guard, args, whole, ties)
            cases += 1
            gains += bool(selected & wins)
            extra += bool((selected - splice) & wins)
            feasible_ties += tie_count
    return cases, gains, extra, feasible_ties


if __name__ == "__main__":
    print("n  patterns  two_pass_beats_static  two_pass_beats_segment  chosen_tied_ranks")
    counts = [test_size(n) for n in range(1, 6)]
    for n, line in enumerate(counts, 1):
        print(n, *line)
    totals = tuple(map(sum, zip(*counts)))
    if totals[0] != 7199:
        raise AssertionError(totals)
    print("total", *totals)
    print("Both guards passed. Gains count patterns with at least one strict win.")
