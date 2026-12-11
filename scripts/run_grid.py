"""Run the full experiment grid over every answerable question. Each configuration is run once; dev and test questions are scored
in the same run and kept apart by the `split` field. Choices (best chunker, fusion weight, headline configuration) are made from
dev rows only; see scripts/build_report.py.

    uv run python scripts/run_grid.py            # full grid
    uv run python scripts/run_grid.py --only heading512   # one chunker
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from docsragbench import chunking, corpus, embed, evalrun, questions, rerank, retrieval  # noqa: E402

CHUNKERS = list(chunking.STRATEGIES)
EMBEDDERS = ["bge-small", "minilm", "bge-base"]
WEIGHTS = [0.3, 0.5, 0.7]


def configs(chunker):
    out = [dict(mode="bm25")]
    out += [dict(mode="dense", embedder=e) for e in EMBEDDERS]
    out += [dict(mode="hybrid_rrf", embedder="bge-small")]
    out += [dict(mode="hybrid_weighted", embedder="bge-small", weight=w) for w in WEIGHTS]
    out += [dict(mode="hybrid_rerank", embedder="bge-small", reranker="minilm-ce", depth=20)]
    out += [dict(mode="hybrid_rerank", embedder="bge-small", reranker="minilm-ce", depth=d) for d in (10, 50)]
    out += [dict(mode="hybrid_rerank", embedder="bge-small", reranker="bge-reranker-base", depth=20)]
    if chunker == "heading512":
        out += [dict(mode="hybrid_rrf", embedder="minilm"), dict(mode="hybrid_rrf", embedder="bge-base")]
    return out


def name_of(chunker, c):
    parts = [chunker, c.get("embedder", "none"), c["mode"]]
    if "weight" in c:
        parts.append(f"w{c['weight']}")
    if "reranker" in c:
        parts += [c["reranker"], f"d{c['depth']}"]
    return "__".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="run one chunker only")
    ap.add_argument("--force", action="store_true", help="re-run configurations that already have results")
    args = ap.parse_args()
    docs, qs = corpus.load(), questions.load()
    problems = questions.validate(qs, docs)
    if problems:
        sys.exit("question file invalid:\n" + "\n".join(problems))
    embedders, rerankers = {}, {}
    for chunker in CHUNKERS:
        if args.only and chunker != args.only:
            continue
        chunks = chunking.chunk_corpus(docs, chunker)
        print(f"[{chunker}] {len(chunks)} chunks", flush=True)
        indexes = {}
        for c in configs(chunker):
            name = name_of(chunker, c)
            if not args.force and (evalrun.RESULTS / name / "results.json").exists():
                continue
            emb = c.get("embedder")
            if emb not in indexes:
                t0 = time.time()
                if emb and emb not in embedders:
                    embedders[emb] = embed.make_embedder(emb)
                indexes[emb] = retrieval.Index(chunks, embedders.get(emb))
                print(f"  index {emb}: {time.time() - t0:.0f}s", flush=True)
            rr = None
            if "reranker" in c:
                rr = rerankers.setdefault(c["reranker"], rerank.make_reranker(c["reranker"]))
            r = retrieval.Retriever(indexes[emb], c["mode"], weight=c.get("weight", 0.5), reranker=rr, rerank_depth=c.get("depth", 20))
            rows = evalrun.evaluate(r, qs)
            evalrun.save(name, dict(chunker=chunker, **c), rows, extra_meta=dict(n_chunks=len(chunks)))
            print("  done", name, flush=True)


if __name__ == "__main__":
    main()
