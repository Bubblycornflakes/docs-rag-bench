"""Dense (FAISS), sparse (BM25), fusion and re-ranking over a list of chunks."""
import hashlib
from pathlib import Path

import numpy as np

from .bm25 import BM25

CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "index_cache"
MODES = ("bm25", "dense", "hybrid_rrf", "hybrid_weighted", "hybrid_rerank")


def rrf(rankings, k=60):
    """Reciprocal rank fusion of several ranked lists of item ids. Returns [(id, score)] best first."""
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def _minmax(pairs):
    if not pairs:
        return {}
    vals = [s for _, s in pairs]
    lo, hi = min(vals), max(vals)
    return {i: (s - lo) / (hi - lo) if hi > lo else 1.0 for i, s in pairs}


def weighted(dense, sparse, w=0.5):
    """Weighted sum of min-max normalised scores. `w` is the weight of the dense score."""
    d, s = _minmax(dense), _minmax(sparse)
    ids = set(d) | set(s)
    return sorted(((i, w * d.get(i, 0.0) + (1 - w) * s.get(i, 0.0)) for i in ids), key=lambda kv: (-kv[1], kv[0]))


class Index:
    def __init__(self, chunks, embedder=None, cache_key=None, cache_dir=None):
        self.chunks = chunks
        self.embedder = embedder
        self.bm25 = BM25([c.index_text for c in chunks])
        self.faiss = None
        if embedder is not None:
            import faiss
            faiss.omp_set_num_threads(1)   # avoids an OpenMP clash with PyTorch on macOS; single queries are fast anyway
            vectors = self._embed(cache_key, cache_dir)
            self.faiss = faiss.IndexFlatIP(vectors.shape[1])
            self.faiss.add(vectors)
            self.vectors = vectors

    def _embed(self, cache_key, cache_dir):
        texts = [f"{c.title}\n{c.index_text}" for c in self.chunks]
        h = hashlib.sha256(("\n".join(texts) + self.embedder.name).encode()).hexdigest()[:20]
        folder = Path(cache_dir) if cache_dir else CACHE_DIR
        path = folder / f"{h}.npy"
        if path.exists():
            return np.load(path)
        vectors = self.embedder.encode(texts, batch_size=32)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
        return vectors

    def dense(self, query, k):
        q = self.embedder.encode([query], is_query=True)
        scores, ids = self.faiss.search(q, min(k, len(self.chunks)))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    def sparse(self, query, k):
        return self.bm25.search(query, k)


def _dedupe(chunks_scored, chunks):
    """Sentence windows from neighbouring sentences can be identical; keep the best-ranked copy."""
    seen, out = set(), []
    for i, s in chunks_scored:
        c = chunks[i]
        key = (c.doc, c.start, c.end)
        if key not in seen:
            seen.add(key)
            out.append((i, s))
    return out


class Retriever:
    def __init__(self, index, mode="hybrid_rrf", first_stage=50, rerank_depth=20, weight=0.5, reranker=None, rrf_k=60):
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode}")
        if mode in ("dense", "hybrid_rrf", "hybrid_weighted", "hybrid_rerank") and index.faiss is None:
            raise ValueError(f"mode {mode} needs an embedder")
        if mode == "hybrid_rerank" and reranker is None:
            raise ValueError("hybrid_rerank needs a reranker")
        self.index, self.mode, self.first_stage, self.rerank_depth = index, mode, first_stage, rerank_depth
        self.weight, self.reranker, self.rrf_k = weight, reranker, rrf_k

    def retrieve(self, query, top_k=20):
        """Ranked list of Chunk, best first, duplicates removed."""
        ix, chunks, n = self.index, self.index.chunks, self.first_stage
        if self.mode == "bm25":
            ranked = ix.sparse(query, n)
        elif self.mode == "dense":
            ranked = ix.dense(query, n)
        elif self.mode == "hybrid_weighted":
            ranked = weighted(ix.dense(query, n), ix.sparse(query, n), self.weight)
        else:
            fused = rrf([[i for i, _ in ix.dense(query, n)], [i for i, _ in ix.sparse(query, n)]], self.rrf_k)
            ranked = fused
            if self.mode == "hybrid_rerank":
                head = _dedupe(fused, chunks)[:self.rerank_depth]
                scores = self.reranker.score(query, [chunks[i].text for i, _ in head])
                order = np.argsort(-scores, kind="stable")
                ranked = [(head[j][0], float(scores[j])) for j in order]
        return [chunks[i] for i, _ in _dedupe(ranked, chunks)[:top_k]]
