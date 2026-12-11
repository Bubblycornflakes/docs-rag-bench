"""Embedders. The hash embedder is deterministic and needs no download; it exists for unit tests and the smoke job."""
import hashlib
import re

import numpy as np

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _normalise(x):
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


class HashEmbedder:
    """Bag of hashed word unigrams and bigrams. Texts that share words get similar vectors."""
    def __init__(self, dim=512):
        self.dim, self.name = dim, f"hash-{dim}"

    def _vec(self, text):
        v = np.zeros(self.dim, dtype=np.float32)
        words = re.findall(r"[a-z0-9_]+", text.lower())
        for w in words + [a + " " + b for a, b in zip(words, words[1:])]:
            h = int.from_bytes(hashlib.blake2b(w.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 40) & 1 else -1.0
        return v

    def encode(self, texts, batch_size=64, is_query=False):
        return _normalise([self._vec(t) for t in texts])


class SentenceTransformerEmbedder:
    def __init__(self, model_name, device=None):
        import torch
        from sentence_transformers import SentenceTransformer
        device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = min(self.model.max_seq_length or 512, 512)
        self.name, self.is_bge = model_name, "bge" in model_name.lower()

    def encode(self, texts, batch_size=32, is_query=False):
        if is_query and self.is_bge:
            texts = [BGE_QUERY_PREFIX + t for t in texts]
        return _normalise(self.model.encode(list(texts), batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True))


EMBEDDERS = {
    "bge-small": "BAAI/bge-small-en-v1.5",
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge-base": "BAAI/bge-base-en-v1.5",
}


def make_embedder(key):
    if key.startswith("hash"):
        return HashEmbedder(int(key.split("-")[1]) if "-" in key else 512)
    return SentenceTransformerEmbedder(EMBEDDERS.get(key, key))
