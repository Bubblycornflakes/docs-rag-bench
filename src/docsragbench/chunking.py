"""Four chunking strategies. Every chunk is a character span of its source document, so gold labels (also spans) work for all of them.

Sizes are counted in simple tokens: runs of word characters, or single punctuation marks. This is not any model's tokenizer; it
only keeps the strategies comparable and cheap to compute.
"""
import re
from dataclasses import dataclass

TOKEN = re.compile(r"\w+|[^\w\s]")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z`*#(\"“])|\n{2,}|\n(?=#{1,6} )")


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    title: str
    start: int
    end: int
    text: str          # what is shown to the re-ranker and the generator
    index_text: str    # what is embedded and matched by BM25 (equals text except for sentence windows)


def _spans(text, pattern):
    return [(m.start(), m.end()) for m in pattern.finditer(text)]


def _mk(doc, n, start, end, index_span=None):
    text = doc.text[start:end]
    index_text = doc.text[index_span[0]:index_span[1]] if index_span else text
    return Chunk(f"{doc.id}#{n}", doc.id, doc.title, start, end, text, index_text)


def fixed(doc, size=512, overlap=0):
    """Windows of `size` tokens, stepping by size - overlap tokens."""
    toks = _spans(doc.text, TOKEN)
    step = max(1, size - overlap)
    chunks, n = [], 0
    for i in range(0, len(toks), step):
        window = toks[i:i + size]
        if not window:
            break
        chunks.append(_mk(doc, n, window[0][0], window[-1][1]))
        n += 1
        if i + size >= len(toks):
            break
    return chunks


def _n_tokens(text):
    return len(TOKEN.findall(text))


def heading_aware(doc, max_tokens=512):
    """Keep each markdown section whole when it fits; otherwise pack its paragraphs greedily, splitting an oversize paragraph by tokens."""
    text = doc.text
    bounds = [m.start() for m in re.finditer(r"^#{1,6} ", text, re.M)]
    if not bounds or bounds[0] != 0:
        bounds.insert(0, 0)
    bounds.append(len(text))
    pieces = []
    for a, b in zip(bounds, bounds[1:]):
        if b > a and text[a:b].strip():
            pieces.append((a, b))
    chunks, n = [], 0

    def emit(a, b):
        nonlocal n
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if b > a:
            chunks.append(_mk(doc, n, a, b))
            n += 1

    for a, b in pieces:
        if _n_tokens(text[a:b]) <= max_tokens:
            emit(a, b)
            continue
        cur_start, cur_end, cur_tokens = None, None, 0
        paras = [(m.start(), m.end()) for m in re.finditer(r"\S[\s\S]*?(?=\n\s*\n|\Z)", text[a:b])]
        for ps, pe in paras:
            ps, pe = ps + a, pe + a
            pt = _n_tokens(text[ps:pe])
            if pt > max_tokens:
                if cur_start is not None:
                    emit(cur_start, cur_end)
                    cur_start = None
                    cur_tokens = 0
                sub = fixed(type(doc)(doc.id, doc.title, text[ps:pe]), max_tokens, 0)
                for c in sub:
                    emit(ps + c.start, ps + c.end)
                continue
            if cur_start is not None and cur_tokens + pt > max_tokens:
                emit(cur_start, cur_end)
                cur_start, cur_tokens = None, 0
            if cur_start is None:
                cur_start = ps
            cur_end = pe
            cur_tokens += pt
        if cur_start is not None:
            emit(cur_start, cur_end)
    return chunks


def sentence_window(doc, window=1):
    """Index single sentences. The chunk returned for a sentence is that sentence plus `window` sentences on each side."""
    text = doc.text
    cuts, last = [], 0
    for m in SENTENCE_END.finditer(text):
        if m.start() > last:
            cuts.append((last, m.start()))
        last = m.end()
    if last < len(text):
        cuts.append((last, len(text)))
    cuts = [(a, b) for a, b in cuts if text[a:b].strip()]
    chunks = []
    for i, (a, b) in enumerate(cuts):
        lo, hi = cuts[max(0, i - window)][0], cuts[min(len(cuts) - 1, i + window)][1]
        chunks.append(_mk(doc, i, lo, hi, index_span=(a, b)))
    return chunks


STRATEGIES = {
    "fixed256": lambda d: fixed(d, 256, 0),
    "fixed512_o15": lambda d: fixed(d, 512, 77),
    "heading512": lambda d: heading_aware(d, 512),
    "sentence_window": lambda d: sentence_window(d, 1),
}


def chunk_corpus(docs, strategy):
    fn = STRATEGIES[strategy]
    return [c for d in docs for c in fn(d)]
