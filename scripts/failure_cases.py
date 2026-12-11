"""List test questions where a system misses a gold span in its top 5, with the gold text and the top results, so causes can be assigned by reading.

    uv run python scripts/failure_cases.py <run-name> [--split test]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_report  # noqa: E402
from docsragbench import chunking, corpus, questions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--split", default="test")
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()
    runs = build_report.load_runs()
    run = runs[args.run]
    docs = corpus.load()
    text = {d.id: d.text for d in docs}
    qs = {q["id"]: q for q in questions.load()}
    chunks = {c.id: c for c in chunking.chunk_corpus(docs, run["config"]["chunker"])}
    misses = [r for r in run["rows"] if r["split"] == args.split and r["metrics"]["recall@5"] < 1]
    print(f"{len(misses)} of {sum(1 for r in run['rows'] if r['split'] == args.split)} questions with recall@5 < 1 for {args.run}\n")
    for r in misses:
        q = qs[r["id"]]
        print(f"=== {q['id']} ({q['type']}) recall@5={r['metrics']['recall@5']:.2f} recall@20={r['metrics']['recall@20']:.2f} mrr={r['metrics']['mrr@10']:.2f}")
        print("Q:", q["question"])
        for s in q["gold_spans"]:
            print(f"GOLD [{s['doc']}]:", text[s["doc"]][s["start"]:s["end"]].replace("\n", " ")[:300])
        for cid in r["ranked"][:args.k]:
            c = chunks[cid]
            print(f"  top {cid}: {c.text[:160]!r}")
        print()


if __name__ == "__main__":
    main()
