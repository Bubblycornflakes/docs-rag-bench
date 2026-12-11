"""Cross-encoder re-rankers. The overlap re-ranker is a deterministic stand-in for tests."""
import re

import numpy as np

RERANKERS = {
    "minilm-ce": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "bge-reranker-base": "BAAI/bge-reranker-base",
}


class OverlapReranker:
    name = "overlap"

    def score(self, query, texts):
        q = set(re.findall(r"[a-z0-9_]+", query.lower()))
        return np.array([len(q & set(re.findall(r"[a-z0-9_]+", t.lower()))) / (len(q) or 1) for t in texts])


class CrossEncoderReranker:
    def __init__(self, model_name, device=None):
        import torch
        from sentence_transformers import CrossEncoder
        device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = CrossEncoder(model_name, device=device, max_length=512)
        self.name = model_name

    def score(self, query, texts):
        return np.asarray(self.model.predict([(query, t) for t in texts], batch_size=16, show_progress_bar=False))


def make_reranker(key):
    if key == "overlap":
        return OverlapReranker()
    return CrossEncoderReranker(RERANKERS.get(key, key))
