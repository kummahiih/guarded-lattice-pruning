"""GLP-25 scoring of held-out, already encoded examples. Keep per-query data private."""

from collections.abc import Mapping
from math import fsum
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

from .evaluation import RetrievalMetrics, score_retrieval
from .minilm_preflight import trial_plan


class Retrieval(NamedTuple):
    ndcg_at_10: float
    recall_at_10: float
    per_query: Mapping[str, RetrievalMetrics]


class PairedSummary(NamedTuple):
    ndcg_delta: float
    lower: float
    upper: float
    recall_delta: float


def embedding(hidden, attention_mask):
    """Mean-pool valid final hidden states for one example and L2-normalize."""
    states, mask = np.asarray(hidden), np.asarray(attention_mask)
    if (states.ndim != 3 or states.shape[0] != 1 or not states.shape[2]
            or states.dtype != np.float32 or not np.isfinite(states).all()
            or mask.shape != states.shape[:2] or mask.dtype.kind not in "biu"
            or not np.all((mask == 0) | (mask == 1)) or not mask.any()):
        raise ValueError("expected finite FP32 hidden states and a nonempty binary mask")
    with np.errstate(over="ignore", invalid="ignore"):
        pooled = states[mask.astype(bool)].mean(axis=0)
        norm = np.linalg.norm(pooled)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("invalid pooled norm")
    return pooled / norm


def _vectors(records):
    if not records or any(not isinstance(key, str) or not key for key in records):
        raise ValueError("expected nonempty retrieval IDs")
    ids = sorted(records)
    values = np.stack([records[key] for key in ids])
    if (values.ndim != 2 or values.dtype.kind != "f" or not np.isfinite(values).all()
            or not np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-6, rtol=0)):
        raise ValueError("expected finite unit vectors")
    return ids, values


def retrieve(queries, corpus, judgments) -> Retrieval:
    """Rank one query at a time with FP64 dot products and ascending ID ties."""
    if queries.keys() != judgments.keys() or queries.keys() & corpus.keys():
        raise ValueError("missing judgments or overlapping retrieval IDs")
    query_ids, vectors = _vectors(queries)
    doc_ids, matrix = _vectors(corpus)
    if vectors.shape[1] != matrix.shape[1]:
        raise ValueError("inconsistent embedding dimensions")
    results = {}
    for query, vector in zip(query_ids, vectors, strict=True):
        labels = tuple(judgments[query])
        if any(doc not in corpus for doc, _ in labels):
            raise ValueError("judgment outside the corpus")
        scores = np.einsum("ij,j->i", matrix, vector, dtype=np.float64)
        ranking = [doc_ids[i] for i in np.argsort(-scores, kind="stable")[:10]]
        results[query] = score_retrieval({query: ranking}, {query: labels})
    return Retrieval(
        fsum(row.ndcg_at_10 for row in results.values()) / len(results),
        float(sum(row.recall_at_10 for row in results.values()) / len(results)),
        MappingProxyType(results),
    )


def paired_summary(proposal: Mapping[int, Retrieval],
                   baseline: Mapping[int, Retrieval]) -> PairedSummary:
    """Compare two complete GLP-24 curves with a paired query bootstrap."""
    widths = tuple(row.retained_width for row in trial_plan().budgets.rows)
    if proposal.keys() != set(widths) or baseline.keys() != set(widths):
        raise ValueError("expected all seven matched widths")
    queries = proposal[widths[0]].per_query.keys()
    if len(queries) != 300 or any(arm[w].per_query.keys() != queries
                                  for arm in (proposal, baseline) for w in widths):
        raise ValueError("expected the same 300 queries throughout")
    ids = sorted(queries)
    values = np.array([[[arm[w].per_query[q] for q in ids] for w in widths]
                       for arm in (proposal, baseline)], dtype=np.float64)
    if not np.all((0 <= values) & (values <= 1)):
        raise ValueError("invalid retrieval metrics")
    # Average the paired differences within each whole query first. Resampling
    # these rows preserves the same draw across all widths and both arms.
    changes = (values[0] - values[1]).mean(axis=0)
    draws = np.random.default_rng(2403).choice(changes[:, 0], size=(2000, len(ids)))
    low, high = np.percentile(draws.mean(axis=1), [2.5, 97.5])
    return PairedSummary(float(changes[:, 0].mean()), float(low), float(high),
                         float(changes[:, 1].mean()))
