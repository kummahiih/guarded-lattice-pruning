"""Group labels, permutations and original input coordinates."""

from collections.abc import Sequence


def _sequence(values, name):
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a sequence")
    return tuple(values)


def validate_order(order, n, name="order"):
    """Return a tuple containing each label in range(n) exactly once."""
    order = _sequence(order, name)
    if any(type(label) is not int for label in order):
        raise TypeError(f"{name} must contain integer labels")
    error = f"{name} must be a permutation of range({n})"
    if len(order) != n:
        raise ValueError(error)
    seen = bytearray(n)
    for label in order:
        if not 0 <= label < n or seen[label]:
            raise ValueError(error)
        seen[label] = 1
    return order


def coordinates(groups, labels):
    """Expand validated group labels into original coordinate IDs."""
    return tuple(i for label in labels for i in groups[label])


def validate_groups(groups, d):
    """Freeze an equal-width partition of the d input coordinates."""
    groups = tuple(
        _sequence(group, "each group") for group in _sequence(groups, "groups")
    )
    if not groups or not groups[0] or any(len(g) != len(groups[0]) for g in groups):
        raise ValueError("groups must be nonempty and have equal width")
    validate_order(coordinates(groups, range(len(groups))), d, "group coordinates")
    return groups
