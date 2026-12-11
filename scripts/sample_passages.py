"""Sample passages for question writing: spread over documents, no document dominates, headings and code skipped.

    uv run python scripts/sample_passages.py --n 120 --seed 17 --out data/passages_sample.jsonl
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from docsragbench import corpus  # noqa: E402


def candidates(doc):
    """Paragraph-sized passages of 200 to 900 characters that are prose (not code, not headings)."""
    out = []
    for m in re.finditer(r"\S[\s\S]*?(?=\n\s*\n|\Z)", doc.text):
        t = m.group(0)
        if 200 <= len(t) <= 900 and not t.startswith(("```", "#", "|", "- ", "**")) and "```" not in t and len(t.split()) > 35:
            out.append((m.start(), m.end()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out", default="data/passages_sample.jsonl")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    docs = corpus.load()
    pool = []
    for d in docs:
        c = candidates(d)
        rng.shuffle(c)
        pool.extend((d, s, e, i) for i, (s, e) in enumerate(c[:3]))      # at most 3 per document
    rng.shuffle(pool)
    chosen = pool[:args.n]
    with open(args.out, "w") as fh:
        for k, (d, s, e, _) in enumerate(chosen):
            fh.write(json.dumps(dict(pid=f"p{k:03d}", doc=d.id, title=d.title, start=s, end=e, text=d.text[s:e])) + "\n")
    print(len(chosen), "passages from", len({c[0].id for c in chosen}), "documents")


if __name__ == "__main__":
    main()
