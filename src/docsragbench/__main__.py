"""Ask a question: retrieve with the selected configuration and answer with a local model.

    uv run python -m docsragbench "What is the default value of work_mem?"
    uv run python -m docsragbench --no-llm "What is the default value of work_mem?"     # show retrieved passages only
"""
import argparse

from . import chunking, corpus, embed, generate, rerank, retrieval


def main():
    ap = argparse.ArgumentParser(prog="docsragbench")
    ap.add_argument("question")
    ap.add_argument("--no-llm", action="store_true", help="only show the retrieved passages")
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    docs = corpus.load()
    index = retrieval.Index(chunking.chunk_corpus(docs, "fixed256"), embed.make_embedder("bge-small"))
    r = retrieval.Retriever(index, "hybrid_rerank", reranker=rerank.make_reranker("bge-reranker-base"), rerank_depth=20)
    chunks = r.retrieve(args.question, args.k)
    print("Retrieved:")
    for c in chunks:
        print(f"  [{c.id}] {c.text[:110]!r}")
    if not args.no_llm:
        print("\nAnswer:\n" + generate.OllamaClient(args.model).chat(generate.build_messages(args.question, chunks)))


if __name__ == "__main__":
    main()
