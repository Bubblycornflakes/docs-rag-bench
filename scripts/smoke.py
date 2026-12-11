"""Smoke test with real models on the small fixture corpus: bge-small and the MiniLM cross-encoder must find most fixture answers.
Needs the public Hugging Face models (no token). Not a benchmark: a check that the real pipeline runs end to end."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from docsragbench import chunking, corpus, embed, metrics, questions, rerank, retrieval  # noqa: E402

docs = corpus.load(corpus.FIXTURE_DIR)
qs = questions.answerable(questions.load(corpus.FIXTURE_DIR.parent / "questions.jsonl"))
chunks = chunking.chunk_corpus(docs, "heading512")
index = retrieval.Index(chunks, embed.make_embedder("bge-small"), cache_dir="/tmp/smoke-cache")
ce = rerank.make_reranker("minilm-ce")
floors = {"dense": 0.7, "hybrid_rrf": 0.7, "hybrid_rerank": 0.7, "bm25": 0.7}
failed = False
for mode, floor in floors.items():
    r = retrieval.Retriever(index, mode, reranker=ce if mode == "hybrid_rerank" else None)
    recall = sum(metrics.question_metrics(r.retrieve(q["question"], 5), q["gold_spans"])["recall@5"] for q in qs) / len(qs)
    print(f"{mode}: recall@5 = {recall:.2f} (floor {floor})")
    failed |= recall < floor
sys.exit(1 if failed else 0)
