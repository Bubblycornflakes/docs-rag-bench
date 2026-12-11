"""Retrieval metrics, bootstrap intervals and a paired bootstrap for differences between systems."""
import math

import numpy as np

from .relevance import covered_spans


def question_metrics(ranked_chunks, spans, ks=(1, 3, 5, 10, 20)):
    """Metrics for one question. `ranked_chunks` is the ranked list of chunks, best first.
    recall@k is the share of gold spans covered by some chunk in the top k. MRR@10 uses the first chunk covering any span.
    nDCG@10 uses binary relevance (a chunk is relevant if it covers any span); the ideal list has min(#spans, 10) relevant chunks."""
    covered_at = [covered_spans(c, spans) for c in ranked_chunks]
    out = {}
    for k in ks:
        got = set().union(*covered_at[:k]) if covered_at[:k] else set()
        out[f"recall@{k}"] = len(got) / len(spans)
    first = next((i for i, c in enumerate(covered_at[:10]) if c), None)
    out["mrr@10"] = 0.0 if first is None else 1.0 / (first + 1)
    gains = [1.0 if c else 0.0 for c in covered_at[:10]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(spans), 10)))
    out["ndcg@10"] = dcg / ideal if ideal else 0.0
    return out


def bootstrap_ci(values, n_resamples=10_000, seed=0, alpha=0.05):
    """Mean and percentile bootstrap interval over questions."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return dict(mean=float("nan"), low=float("nan"), high=float("nan"), n=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_resamples, len(v)))
    means = v[idx].mean(axis=1)
    return dict(mean=float(v.mean()), low=float(np.quantile(means, alpha / 2)), high=float(np.quantile(means, 1 - alpha / 2)), n=len(v))


def paired_bootstrap(a, b, n_resamples=10_000, seed=0, alpha=0.05):
    """Mean difference (a - b) over the same questions, with a percentile interval. The interval excluding zero is the only
    thing this repository treats as evidence that one system is better than another."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    out = bootstrap_ci(d, n_resamples, seed, alpha)
    out["excludes_zero"] = bool(out["low"] > 0 or out["high"] < 0)
    return out


def wilson(successes, n, z=1.96):
    if n == 0:
        return dict(rate=float("nan"), low=float("nan"), high=float("nan"), n=0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return dict(rate=p, low=max(0.0, centre - half), high=min(1.0, centre + half), n=n)
