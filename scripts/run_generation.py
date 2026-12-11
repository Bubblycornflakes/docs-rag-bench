"""Generate answers for the test questions with a local model for the baseline and the selected system, then score them.

    uv run python scripts/run_generation.py [--model qwen3:8b]

Needs Ollama running with the model pulled. Writes results/gen_<system>/results.json. Greedy decoding, seed 0, thinking off.
The judge is the same small model and is checked against hand labels (see scripts/judge_check.py).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_report  # noqa: E402
from docsragbench import chunking, corpus, embed, evalrun, generate, questions, rerank, retrieval  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    runs = build_report.load_runs()
    ch = build_report.choices(runs)
    systems = {"baseline": build_report.BASELINE, "selected": ch["rerank"]}
    docs, qs = corpus.load(), [q for q in questions.load() if q["split"] == args.split]
    client = generate.OllamaClient(args.model)
    judge_client = generate.OllamaClient(args.judge_model or args.model)
    for label, run_name in systems.items():
        cfg = runs[run_name]["config"]
        chunks = chunking.chunk_corpus(docs, cfg["chunker"])
        index = retrieval.Index(chunks, embed.make_embedder(cfg["embedder"]) if cfg.get("embedder") else None)
        rr = rerank.make_reranker(cfg["reranker"]) if cfg.get("reranker") else None
        r = retrieval.Retriever(index, cfg["mode"], weight=cfg.get("weight", 0.5), reranker=rr, rerank_depth=cfg.get("depth", 20))
        rows = []
        for i, q in enumerate(qs, 1):
            retrieved = r.retrieve(q["question"], 5)
            t0 = time.time()
            answer = client.chat(generate.build_messages(q["question"], retrieved))
            row = dict(id=q["id"], type=q["type"], split=q["split"], answer=answer, retrieved=[c.id for c in retrieved],
                       checks=generate.check_answer(answer, q, retrieved), gen_seconds=round(time.time() - t0, 1))
            if q["type"] != "unanswerable":
                row["judge_correct"] = generate.judge(judge_client, q["question"], q["gold_answer"], answer)
            rows.append(row)
            print(f"[{label}] {i}/{len(qs)} {q['id']}", flush=True)
        evalrun.save(f"gen_{label}", dict(system=label, run=run_name, model=args.model, judge_model=args.judge_model or args.model,
                                         top_k=5, temperature=0, seed=0, **cfg), rows, extra_meta=dict(generator=args.model))


if __name__ == "__main__":
    main()
