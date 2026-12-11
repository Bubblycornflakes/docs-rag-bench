# Design decisions

This file records what was decided and why. The hypotheses section was written before any result file from the full grid was read.

## What is measured

Retrieval quality over a fixed corpus of PostgreSQL 17 documentation pages (296 pages, about 338,000 words) with 88 labelled questions. The questions are split into 32 dev and 56 test. Choices such as the best chunking strategy or fusion weight are made on dev. Tables in the README report test.

## Gold labels are character spans

A gold label is a span of characters in a source page, not a chunk id. A chunk counts as relevant to a span when it covers at least half of the span (`src/docsragbench/relevance.py`). This lets four chunking strategies be compared on one question set. If labels were chunk ids, every change to chunking would invalidate them.

Consequences:
- Gold spans are kept short (the smallest stretch that contains the answer, at most 1200 characters; in practice one to three sentences). A long gold span would make small chunks look bad for covering less than half of it.
- A chunk that covers only part of a long answer can still count as relevant, so recall is slightly generous to larger chunks. The sentence-window strategy returns three sentences around the matched one, so it is penalised when the gold span is longer than the window.

## Chunking

Sizes are counted in simple tokens (word runs and punctuation marks), not any model's tokenizer.

1. `fixed256`: 256 tokens, no overlap.
2. `fixed512_o15`: 512 tokens, 77 tokens (15%) of overlap.
3. `heading512`: markdown sections kept whole when they fit in 512 tokens; larger sections are packed paragraph by paragraph.
4. `sentence_window`: each sentence is indexed on its own; the chunk returned is that sentence and one sentence either side.

Every chunk is embedded with its page title in front, for all four strategies, so the comparison is about chunk boundaries and not about context.

## Retrieval

- Dense: FAISS `IndexFlatIP` over L2-normalised vectors (exact search; the corpus has a few thousand chunks, so an approximate index would add noise and no speed that matters).
- Sparse: BM25 (k1 = 1.2, b = 0.75) written in this repository. The tokenizer keeps identifiers such as `work_mem` whole and also indexes `work` and `mem`.
- Fusion: reciprocal rank fusion with k = 60, and a weighted sum of min-max normalised scores with the weight chosen on dev from 0.3, 0.5, 0.7.
- Re-ranking: a cross-encoder scores the top 10, 20 or 50 fused candidates; the top 5 are returned.
- Embedding models: `bge-small-en-v1.5` (default), `all-MiniLM-L6-v2`, `bge-base-en-v1.5`. Re-rankers: `ms-marco-MiniLM-L-6-v2`, `bge-reranker-base`.
- Duplicate results are removed: sentence windows from neighbouring sentences can be identical.

## Hypotheses (written before the full grid results were read)

The only numbers seen before this was written: a single trial of three systems on 75 draft questions (dev split only) while testing the code, in which BM25 scored higher than dense retrieval.

1. BM25 will be at least as good as the dense models on the exact-term and numeric questions, because the questions name parameters and the pages use the same words.
2. Dense retrieval will be better than BM25 on the paraphrase questions.
3. Heading-aware chunks will beat fixed chunks on reference pages (SQL commands, configuration parameters), where one heading covers one idea.
4. Smaller chunks (256 tokens, single sentences) will raise MRR but hurt the two-passage questions.
5. Hybrid fusion will beat both single methods on Recall@5.
6. The cross-encoder will help most where the right chunk is already in the top 20 but not the top 5, and will not rescue questions where it is missing.
7. Differences between embedding models of the same family (bge-small against bge-base) will be small compared with the interval width.

A hypothesis that turns out wrong is reported as wrong.

## Questions

Questions were generated from passages sampled across the corpus (`scripts/sample_passages.py`), one question per passage, with the quoted gold span required to be an exact, unique substring of the page (`scripts/build_questions.py`). They were not reviewed by a human before the results below. Programmatic checks: spans exist and are unique, no near-duplicate questions, split sizes, questions end in a question mark. One draft was removed by hand as a duplicate. This is a known weakness: see LIMITATIONS.md.

Types: lookup, numeric, paraphrase, exact term, two passage, unanswerable. Unanswerable questions are excluded from retrieval metrics and used only for abstention.

## What is not here

No web interface, no authentication, no agents, no fine-tuning, no paid API, no vector database server.

## Hypotheses against results

All figures are test-split Recall@5 unless stated, with 8 to 17 questions per type, so each line is a hint and none is a finding.

1. *BM25 at least as good as dense on exact-term and numeric questions.* Exact-term: tied (both 1.00). Numeric: BM25 0.80, dense 0.90, so the hypothesis was not supported for numeric questions.
2. *Dense better than BM25 on paraphrase.* Supported in direction: dense 0.38, BM25 0.12 (8 questions).
3. *Heading-aware chunks beat fixed chunks.* Not supported. Dense search with heading-aware chunks scored 0.69 against 0.84 for 256-token chunks; hybrid scores were close (0.86, 0.88 and 0.89 for heading, 256 and 512 with overlap). On dev, 256-token chunks gave the best MRR@10 for hybrid search and were selected.
4. *Smaller chunks raise MRR but hurt two-passage questions.* Mixed. Single-sentence windows were worst on almost everything (paraphrase Recall@5 0.00, two-passage 0.58). Between 256 and 512 tokens the MRR difference on dev was small (0.78 against 0.77) and two-passage Recall@5 was 0.75 against 0.83 on 6 questions.
5. *Hybrid beats both single methods on Recall@5.* Point estimates agree for the selected chunker (0.88 against 0.79 and 0.84); the intervals overlap. The clearer result is MRR@10, where hybrid search beat the baseline with a paired interval that excludes zero.
6. *The cross-encoder helps where the answer is already in the top 20.* The MiniLM cross-encoder made MRR@10 worse in every setting (paired interval below zero at depths 10, 20 and 50). `bge-reranker-base` made no clear difference (+0.02, interval from -0.05 to +0.10). It did not recover any of the four vocabulary-mismatch misses.
7. *bge-small against bge-base differ by less than the interval.* Supported: MRR@10 0.67 against 0.73, with overlapping intervals.
