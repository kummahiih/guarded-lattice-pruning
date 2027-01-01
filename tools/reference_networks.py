"""Executable fixtures for the exact comparison and its separate CPU profile."""

from fractions import Fraction
from functools import partial

from guarded_lattice_pruning import compact_network
from guarded_lattice_pruning.network import Network


def _identity(weights, bias, rows):
    indices = range(len(weights))
    producer = tuple(tuple(int(i == j) for j in indices) for i in indices)
    return producer, (0,) * len(weights), (weights,), (bias,), rows


NETWORKS = {
    "D": _identity((1, 1, 1), 5, (
        (1, 0, 2), (1, 0, 2), (1, 0, 1), (1, 0, 0),
        (0, 1, 0), (0, 1, 0), (0, 1, 0),
    )),
    "E": _identity((1, 1, -1, 1, 1), 0, (
        (2, 2, 0, 0, 0), (1, 1, 1, 0, 0), (1, 0, 1, 0, 0), (0, 3, 3, 0, 0),
        (0, 1, 1, 0, 0), (0, 1, 1, 0, 0),
        (0, 0, 1, 0, 0), (0, 0, 1, 0, 0), (0, 0, 1, 0, 0),
        (0, 0, 0, 4, 4), (0, 0, 0, 2, 2), (0, 0, 0, 2, 2),
        (0, 0, 0, 0, 2), (0, 0, 0, 0, 2),
    )),
}


def _prepare(inputs, budget, candidate):
    return compact_network(*inputs[:-1], iter(inputs[-1]), budget, candidate=candidate)


def network_cases():
    """Each preparation call starts a fresh stream over the same fixed rows."""
    for name, budget in (("D", 2), ("E", 3)):
        inputs = NETWORKS[name]
        yield name, "original", partial(_prepare, inputs, 0, None)
        yield name, "static", partial(_prepare, inputs, budget, None)
        yield name, "two-pass", partial(_prepare, inputs, budget, "exact")


def network_results():
    """Check actual compact outputs against the original and the planner."""
    expected = {
        "D": {"original": 0, "static": Fraction(23, 7), "two-pass": Fraction(38, 63)},
        "E": {"original": 0, "static": Fraction(103, 56), "two-pass": Fraction(20, 14)},
    }
    for name, method, prepare in network_cases():
        inputs = NETWORKS[name]
        original, rows = Network(*inputs[:-1]), inputs[-1]
        model, plan = prepare()
        budget, = plan.fits
        mse = sum((model(x)[0] - original(x)[0]) ** 2 for x in rows) / len(rows)
        if not mse == plan.losses[budget] == plan.fits[budget][2] == expected[name][method]:
            raise AssertionError((name, method, budget, mse))
        producer, _, consumer, _ = model
        width = len(producer)
        if width != len(inputs[0]) - budget or len(consumer[0]) != width:
            raise AssertionError((name, method, budget, width))
        weights = sum(map(len, producer + consumer))
        record = dict(
            network=name, method=method, deleted=budget, rows=len(rows), mse=mse,
            producer=(width, len(producer[0])), consumer=(len(consumer), width),
            weights=weights,
        )
        if name == "D":
            probe = (0, 2, 0)
            output, = model(probe)
            error = (output - original(probe)[0]) ** 2
            if (output, error) != ((5, 4) if method == "two-pass" else (7, 0)):
                raise AssertionError((method, output, error))
            record.update(probe=probe, output=output, squared_error=error)
        yield record
