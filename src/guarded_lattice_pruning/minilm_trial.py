"""GLP-25 offline comparisons. No acquisition, model loader or authorization.

Pass unpadded sequences in the frozen split order. The caller must enforce
isolation and recheck GLP-24 pins and split identities before a real run.
"""

from collections.abc import Mapping
from hashlib import sha256
from math import isfinite
from typing import NamedTuple

from .minilm_preflight import TrialPlan, _MAX_RSS, trial_plan


class Case(NamedTuple):
    arm: str
    width: int


def cases(plan: TrialPlan) -> tuple[Case, ...]:
    """One baseline, then one condition per unique width and order."""
    d = plan.budgets.original_width
    arms = plan.arms + (("greedy",) if d <= 64 else ())
    return (Case("original", d),) + tuple(
        Case(arm, row.retained_width) for row in plan.budgets.rows for arm in arms
    )


Tokens = Mapping[str, tuple[int, ...]]


class Inputs(NamedTuple):
    calibration: Tokens
    validation: Tokens
    queries: Tokens
    corpus: Tokens
    judgments: Mapping[str, tuple[tuple[str, int], ...]]


class Draw(NamedTuple):
    examples: tuple[tuple[int, ...], ...]
    valid_tokens: int
    sha256: str


def calibration_draw(data: Inputs, sequence_length: int) -> Draw:
    """Check all memberships before fitting. Stop at the first whole-claim overflow."""
    seen = set()
    for split in data[:4]:
        if not split or seen.intersection(split):
            raise ValueError("empty or overlapping trial splits")
        for key, ids in split.items():
            if (not isinstance(key, str) or not key or not key.isprintable()
                    or not isinstance(ids, tuple) or not 0 < len(ids) <= sequence_length
                    or any(type(i) is not int or i <= 0 for i in ids)):
                raise ValueError("expected unpadded token IDs and a valid record ID")
        seen.update(split)
    if data.judgments.keys() != data.queries.keys():
        raise ValueError("missing or unexpected query judgments")
    for labels in data.judgments.values():
        if (not isinstance(labels, tuple) or not labels
                or len(set(doc for doc, _ in labels)) != len(labels)
                or any(doc not in data.corpus or type(g) is not int or g != 1 for doc, g in labels)):
            raise ValueError("invalid test judgments")

    examples = []
    count = 0
    digest = sha256(b"calibration-token-prefix\n")
    for key, ids in data.calibration.items():
        if count + len(ids) > 16384:
            break
        digest.update(f"{key}\t{ids}\n".encode())
        examples.append(ids)
        count += len(ids)
    if not examples:
        raise ValueError("no calibration claim fits")
    return Draw(tuple(examples), count, digest.hexdigest())


def compare(plan, data, prepare, reload):
    """Stream dry-run results, keeping holdout tokens away from the fitter.

    prepare(case, calibration, validation) returns a context manager for
    one export. reload(export) returns an encoder for the reloaded model.
    Exceptions propagate so a failed load cannot silently score the teacher.
    """
    from ._minilm_retrieval import retrieve

    draw = calibration_draw(data, plan.measurement.sequence_length)
    validation = tuple(data.validation.values())
    for case in cases(plan):
        with prepare(case, draw.examples, validation) as export:
            encode = reload(export)
            try:
                queries = {k: encode(tokens) for k, tokens in data.queries.items()}
                corpus = {k: encode(tokens) for k, tokens in data.corpus.items()}
                result = retrieve(queries, corpus, data.judgments)
            finally:
                del encode
        del export, queries, corpus
        yield case, result


class Observation(NamedTuple):
    """Aggregate public measurements for one successful stock reload."""

    parameters: int
    weights_bytes: int
    config_bytes: int
    preparation_peak_bytes: int
    preparation_seconds: float
    macs: int
    ndcg_at_10: float
    recall_at_10: float
    calibration_loss: float
    validation_loss: float
    optimized_loss: float
    distinct: int
    wins: int
    accepted_wins: int
    fallbacks: tuple[str, ...]
    stock_reloaded: bool


def _check_row(row, parameters):
    if not isinstance(row, Observation) or row.stock_reloaded is not True:
        raise ValueError("missing stock reload")
    if row.parameters != parameters:
        raise ValueError("unexpected parameter count")
    for n in (row.parameters, row.weights_bytes, row.config_bytes, row.preparation_peak_bytes, row.macs):
        if type(n) is not int or n <= 0:
            raise ValueError("missing size or count")
    if row.preparation_peak_bytes > _MAX_RSS:
        raise ValueError("preparation peak RSS exceeded the pilot cap")
    for n in (row.preparation_seconds, row.ndcg_at_10, row.recall_at_10,
              row.calibration_loss, row.validation_loss, row.optimized_loss):
        if type(n) not in (int, float) or not isfinite(n) or n < 0:
            raise ValueError("missing or invalid metric")
    if row.ndcg_at_10 > 1 or row.recall_at_10 > 1:
        raise ValueError("invalid retrieval metric")
    if (any(type(n) is not int for n in (row.distinct, row.wins, row.accepted_wins))
            or not 0 <= row.accepted_wins <= row.wins <= row.distinct):
        raise ValueError("invalid selection counts")
    if not isinstance(row.fallbacks, tuple) or any(
        not isinstance(reason, str) or not reason.strip() for reason in row.fallbacks
    ):
        raise ValueError("missing fallback reasons")


def check_measurements(rows, excluded, timings):
    """Check full-size coverage and summarize traces. This cannot approve a run.

    Keys are Case values. Failed cases need an explicit reason and no
    measurements. Per-site detail and query uncertainty remain separate.
    """
    from ._minilm_timing import summarize_timing

    plan = trial_plan()
    original, *reduced = cases(plan)
    expected = {original, *reduced}
    if (rows.keys() & excluded.keys() or rows.keys() | excluded.keys() != expected
            or original not in rows or timings.keys() != rows.keys()
            or any(not isinstance(s, str) or not s.strip() for s in excluded.values())):
        raise ValueError("missing or inconsistent trial coverage")
    parameters = dict(zip((r.retained_width for r in plan.budgets.rows),
                          plan.reduced_parameters, strict=True))
    parameters[original.width] = plan.original_parameters
    summary = {}
    smaller = set()
    base = rows[original]
    for key in (original, *reduced):
        if key in excluded:
            continue
        row = rows[key]
        _check_row(row, parameters[key.width])
        summary[key] = summarize_timing(timings[key], plan.measurement, original=timings[original])
        if (row.parameters < base.parameters
                and row.weights_bytes + row.config_bytes < base.weights_bytes + base.config_bytes):
            smaller.add(key.width)
    if len(smaller) < 3:
        raise ValueError("need three distinct physically smaller exports")
    return summary
