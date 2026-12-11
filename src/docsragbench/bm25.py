"""BM25 (Okapi) with a tokenizer that keeps identifiers such as work_mem whole and also indexes their parts."""
import math
import re
from collections import defaultdict

import numpy as np

WORD = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text):
    out = []
    for w in WORD.findall(text.lower()):
        out.append(w)
        if "_" in w:
            out.extend(p for p in w.split("_") if p)
    return out


class BM25:
    def __init__(self, texts, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.n = len(texts)
        self.postings = defaultdict(list)       # term -> [(doc, tf)]
        lengths = []
        for i, t in enumerate(texts):
            toks = tokenize(t)
            lengths.append(len(toks))
            counts = defaultdict(int)
            for w in toks:
                counts[w] += 1
            for w, c in counts.items():
                self.postings[w].append((i, c))
        self.lengths = np.asarray(lengths, dtype=float)
        self.avg = float(self.lengths.mean()) if self.n else 0.0
        self.post_arrays = {w: (np.array([d for d, _ in p]), np.array([c for _, c in p], dtype=float)) for w, p in self.postings.items()}

    def scores(self, query):
        s = np.zeros(self.n)
        for w in set(tokenize(query)):
            if w not in self.post_arrays:
                continue
            docs, tf = self.post_arrays[w]
            df = len(docs)
            idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
            norm = self.k1 * (1 - self.b + self.b * self.lengths[docs] / self.avg)
            s[docs] += idf * tf * (self.k1 + 1) / (tf + norm)
        return s

    def search(self, query, k):
        s = self.scores(query)
        k = min(k, self.n)
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top], kind="stable")]
        return [(int(i), float(s[i])) for i in top if s[i] > 0]
