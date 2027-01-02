"""Match physical widths before calibration and score held-out rankings separately."""

from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from math import floor, fsum, lcm, log2
from typing import NamedTuple


DEFAULT_REQUESTS = tuple(Fraction(p, 100) for p in (10, 20, 30, 40, 50, 60, 75))


class BudgetRow(NamedTuple):
    retained_width: int
    realized_fraction: Fraction
    requested_fractions: tuple[Fraction, ...]


class BudgetPlan(NamedTuple):
    """Keep the original separate and map every request to its retained width."""

    original_width: int
    group_sizes: tuple[int, ...]
    alignment: int
    assignments: tuple[tuple[Fraction, int], ...]

    @property
    def rows(self) -> tuple[BudgetRow, ...]:
        """One compressed model per width, in order of first request."""
        by_width = {}
        for request, retained in self.assignments:
            by_width.setdefault(retained, []).append(request)
        return tuple(
            BudgetRow(
                retained, Fraction(self.original_width - retained, self.original_width),
                tuple(requests),
            )
            for retained, requests in by_width.items()
        )

    def deleted_groups(self, group_size: int) -> tuple[int, ...]:
        """Planner budgets for one of the matched group sizes, in row order."""
        if type(group_size) is not int:
            raise TypeError("group size must be an integer")
        if group_size not in self.group_sizes:
            raise ValueError("expected a group size used to match the budgets")
        return tuple((self.original_width - row.retained_width) // group_size for row in self.rows)


def matched_budgets(
    width: int,
    group_sizes: Iterable[int] = (1,),
    alignment: int = 8,
    *,
    requests: Iterable[Fraction] = DEFAULT_REQUESTS,
) -> BudgetPlan:
    """Round channel deletion fractions to widths legal for every comparison.

    Each group size describes a uniform partition of the original width.
    The retained width must be aligned, positive and strictly smaller.
    At a midpoint keep more channels. All requests must lie strictly in (0, 1).
    """
    group_sizes = tuple(group_sizes)
    if not group_sizes:
        raise ValueError("at least one group size is required")
    for size in (width, alignment, *group_sizes):
        if type(size) is not int:
            raise TypeError("width, alignment and group sizes must be integers")
        if size <= 0:
            raise ValueError("width, alignment and group sizes must be positive")
    if any(width % size for size in group_sizes):
        raise ValueError("each group size must divide the original width")

    step = lcm(alignment, *group_sizes)
    max_units = (width - 1) // step
    if not max_units:
        raise ValueError("no legal reduction retains a whole group")
    assignments = []
    for request in requests:
        if type(request) not in (int, Fraction):
            raise TypeError("deletion fractions must be exact")
        if not 0 < request < 1:
            raise ValueError("deletion fractions must be strictly between zero and one")
        target_units = (1 - request) * Fraction(width, step)
        units = floor(target_units + Fraction(1, 2))
        assignments.append((request, step * min(max_units, max(1, units))))
    if not assignments:
        raise ValueError("at least one deletion fraction is required")
    return BudgetPlan(width, group_sizes, alignment, tuple(assignments))


class RetrievalMetrics(NamedTuple):
    ndcg_at_10: float
    recall_at_10: Fraction


def _check_id(identifier):
    if not isinstance(identifier, str) or not identifier:
        raise ValueError("query and document IDs must be nonempty strings")


def _by_document(pairs):
    values = {}
    for document, value in pairs:
        _check_id(document)
        if document in values:
            raise ValueError("duplicate document ID")
        values[document] = value
    return values


def rank_documents(scores: Iterable[tuple[str, int | Fraction]]) -> tuple[str, ...]:
    """Order by descending exact score, then ascending document ID before cutoff."""
    by_id = _by_document(scores)
    if any(type(score) not in (int, Fraction) for score in by_id.values()):
        raise TypeError("scores must be integers or Fractions")
    return tuple(sorted(by_id, key=lambda doc: (-by_id[doc], doc)))


def _dcg(grades):
    return fsum(grade / log2(rank + 1) for rank, grade in enumerate(grades, 1))


def _score_query(ranking, judgments):
    if not isinstance(ranking, Sequence) or isinstance(ranking, (str, bytes, bytearray)):
        raise TypeError("a ranking must be a sequence of document IDs")
    for document in ranking:
        _check_id(document)
    if len(set(ranking)) != len(ranking):
        raise ValueError("duplicate document ID in ranking")
    grades = _by_document(judgments)
    if any(type(grade) is not int for grade in grades.values()):
        raise TypeError("relevance grades must be integers")
    if any(grade < 0 for grade in grades.values()):
        raise ValueError("relevance grades must be nonnegative")

    relevant = sum(grade > 0 for grade in grades.values())
    if not relevant:
        return RetrievalMetrics(0.0, Fraction(0))
    top = [grades.get(doc, 0) for doc in ranking[:10]]
    ideal = sorted(grades.values(), reverse=True)[:10]
    hits = sum(grade > 0 for grade in top)
    return RetrievalMetrics(_dcg(top) / _dcg(ideal), Fraction(hits, relevant))


def score_retrieval(
    rankings: Mapping[str, Sequence[str]],
    judgments: Mapping[str, Iterable[tuple[str, int]]],
) -> RetrievalMetrics:
    """Macro-average over the same nonempty query set in both mappings.

    Supply ranked IDs and (document ID, grade) pairs separately for each query.
    IDs must be unique within each list, including beyond rank ten. Unjudged
    hits occupy a rank with zero gain. DCG uses linear grades discounted by
    log2(rank + 1), normalized against the best ten of all judgments. Recall
    counts positive hits among all positives. Queries with no positives,
    including explicit empty judgments, contribute zero to both means.
    """
    if not isinstance(rankings, Mapping) or not isinstance(judgments, Mapping):
        raise TypeError("expected rankings and judgments keyed by query ID")
    if not rankings or rankings.keys() != judgments.keys():
        raise ValueError("rankings and judgments must cover the same nonempty query set")
    results = []
    for query, ranking in rankings.items():
        _check_id(query)
        results.append(_score_query(ranking, judgments[query]))
    return RetrievalMetrics(
        fsum(row.ndcg_at_10 for row in results) / len(results),
        sum(row.recall_at_10 for row in results) / len(results),
    )
