# docs-rag-bench

A small, local retrieval-augmented generation (RAG) system over the PostgreSQL 17 documentation, built to measure what actually helps: four chunking strategies, three embedding models, BM25, dense and hybrid search, cross-encoder re-ranking, and local answer generation, all scored on a labelled question set with confidence intervals and a written failure analysis. Everything runs on a laptop with free models. No API key is needed.

![Recall at k on the test questions](docs/img/recall_at_k.png)

## Results

Corpus: 296 pages of the PostgreSQL 17 manual (about 338,000 words, 2,000 to 19,000 chunks depending on chunking). Questions: 88, split into 32 dev and 56 test, of which 47 test questions have an answer in the manual. Choices (chunking, fusion weight, re-ranker setting) were made on dev. The tables report test.

<!-- results:headline:start -->
| System | Recall@5 | MRR@10 | nDCG@10 | MRR@10 difference to baseline (paired) |
| --- | --- | --- | --- | --- |
| Dense baseline (fixed 512, 15% overlap, bge-small) | 0.84 (0.73 to 0.94) | 0.62 (0.51 to 0.73) | 0.68 (0.57 to 0.79) | reference |
| BM25 (fixed256) | 0.79 (0.67 to 0.89) | 0.70 (0.58 to 0.81) | 0.71 (0.60 to 0.81) | +0.08 (-0.05 to +0.21) (not clear) |
| Dense (fixed256, bge-small) | 0.84 (0.73 to 0.94) | 0.67 (0.55 to 0.77) | 0.70 (0.60 to 0.79) | +0.05 (-0.05 to +0.14) (not clear) |
| Hybrid RRF (fixed256, bge-small) | 0.88 (0.79 to 0.96) | 0.77 (0.66 to 0.87) | 0.79 (0.68 to 0.87) | +0.16 (+0.04 to +0.27) |
| Hybrid weighted fusion (weight selected on dev) | 0.81 (0.69 to 0.91) | 0.77 (0.65 to 0.87) | 0.77 (0.66 to 0.86) | +0.15 (+0.03 to +0.27) |
| Hybrid RRF + cross-encoder (re-ranker setting selected on dev) | 0.87 (0.78 to 0.96) | 0.79 (0.69 to 0.89) | 0.79 (0.69 to 0.88) | +0.18 (+0.07 to +0.29) |

Test split, 47 answerable questions. Values are means with 95% bootstrap intervals over questions.
<!-- results:headline:end -->

What this shows, and what it does not:

- Combining keyword search and dense search beat a dense-only baseline on MRR@10, and the paired interval excludes zero. Dense-only and BM25-only were not clearly better than the baseline.
- The default MiniLM cross-encoder made ranking worse. The larger `bge-reranker-base` made no clear difference. Re-ranking was not worth its cost here.
- With 47 test questions, most intervals are wide and overlap. Only the paired differences marked without "(not clear)" are treated as evidence.
- The questions were generated from sampled passages and were not reviewed by a person. See [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

### Chunking

<!-- results:chunking:start -->
| Chunking | BM25 Recall@5 | Dense Recall@5 | Hybrid RRF Recall@5 | Hybrid + MiniLM re-rank Recall@5 |
| --- | --- | --- | --- | --- |
| fixed256 | 0.79 (0.67 to 0.89) | 0.84 (0.73 to 0.94) | 0.88 (0.79 to 0.96) | 0.84 (0.73 to 0.94) |
| fixed512_o15 | 0.83 (0.70 to 0.94) | 0.84 (0.73 to 0.94) | 0.89 (0.81 to 0.98) | 0.87 (0.77 to 0.96) |
| heading512 | 0.80 (0.68 to 0.90) | 0.69 (0.55 to 0.82) | 0.86 (0.76 to 0.95) | 0.83 (0.72 to 0.93) |
| sentence_window | 0.64 (0.51 to 0.77) | 0.74 (0.63 to 0.86) | 0.67 (0.54 to 0.80) | 0.83 (0.72 to 0.93) |

Test split. Recall@5 with 95% intervals.
<!-- results:chunking:end -->

Single-sentence windows were the worst choice for every method. Heading-aware chunks did not beat fixed-size chunks, which was the opposite of the hypothesis written before the runs (see [docs/DESIGN.md](docs/DESIGN.md)).

### Embedding models

<!-- results:embedders:start -->
| Embedding model (dense only) | Recall@5 | MRR@10 |
| --- | --- | --- |
| minilm | 0.85 (0.74 to 0.94) | 0.66 (0.55 to 0.77) |
| bge-small | 0.84 (0.73 to 0.94) | 0.67 (0.55 to 0.77) |
| bge-base | 0.87 (0.78 to 0.96) | 0.73 (0.63 to 0.83) |

Test split, chunking fixed256.
<!-- results:embedders:end -->

### Re-ranking

<!-- results:rerank:start -->
| Re-ranker | Candidates re-ranked | Recall@5 | MRR@10 | MRR@10 difference to hybrid RRF (paired) |
| --- | --- | --- | --- | --- |
| none (hybrid RRF) |  | 0.88 (0.79 to 0.96) | 0.77 (0.66 to 0.87) | reference |
| bge-reranker-base | 20 | 0.87 (0.78 to 0.96) | 0.79 (0.69 to 0.89) | +0.02 (-0.05 to +0.10) (not clear) |
| minilm-ce | 10 | 0.83 (0.72 to 0.93) | 0.66 (0.55 to 0.77) | -0.11 (-0.19 to -0.03) |
| minilm-ce | 20 | 0.84 (0.73 to 0.94) | 0.68 (0.57 to 0.78) | -0.09 (-0.19 to -0.00) |
| minilm-ce | 50 | 0.84 (0.73 to 0.94) | 0.67 (0.56 to 0.77) | -0.10 (-0.20 to -0.01) |

Test split, chunking fixed256.
<!-- results:rerank:end -->

### By question type

<!-- results:bytype:start -->
| Question type | BM25 Recall@5 | Dense Recall@5 | Hybrid RRF Recall@5 | + re-rank Recall@5 |
| --- | --- | --- | --- | --- |
| lookup (n=17) | 1.00 | 1.00 | 1.00 | 1.00 |
| numeric (n=10) | 0.80 | 0.90 | 1.00 | 0.90 |
| paraphrase (n=8) | 0.12 | 0.38 | 0.50 | 0.50 |
| exact_term (n=6) | 1.00 | 1.00 | 1.00 | 1.00 |
| two_passage (n=6) | 0.83 | 0.75 | 0.75 | 0.83 |

Test split. Few questions per type: read these as hints, not results.
<!-- results:bytype:end -->

Exact-term and lookup questions are close to solved by every system. Paraphrase questions, where the question shares few words with the manual, are where systems differ and where most failures sit. All four vocabulary-mismatch misses of the selected system are paraphrase questions; see [docs/FAILURES.md](docs/FAILURES.md).

### Choices made on the dev questions

<!-- results:dev:start -->
Chunker selection (hybrid RRF, bge-small, dev):

| Chunking | MRR@10 | Recall@5 |
| --- | --- | --- |
| fixed256 | 0.783 | 0.815 |
| fixed512_o15 | 0.771 | 0.870 |
| heading512 | 0.707 | 0.815 |
| sentence_window | 0.643 | 0.759 |

Fusion choice (dev):

| Fusion | MRR@10 | Recall@5 |
| --- | --- | --- |
| weighted fusion, dense weight 0.3 | 0.815 | 0.870 |
| weighted fusion, dense weight 0.5 | 0.798 | 0.852 |
| weighted fusion, dense weight 0.7 | 0.770 | 0.815 |
| RRF (k=60) | 0.783 | 0.815 |
<!-- results:dev:end -->

### Answers from a local model

The selected retrieval and the baseline retrieval each fed the top 5 chunks to `qwen3:8b` through Ollama, and the answers were checked.

<!-- results:gen:start -->
| System | Gold passage in the 5 chunks given to the model | Numeric answers matching the gold number | Answers whose citations all exist in the context | Unanswerable questions correctly declined | Judged correct, all answerable (weak judge) | Judged correct when the gold passage was in context |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline retrieval (dense, fixed 512, bge-small) | 40/47 = 0.85 (0.72 to 0.93) | 9/10 = 0.90 (0.60 to 0.98) | 44/45 = 0.98 (0.88 to 1.00) | 4/9 = 0.44 (0.19 to 0.73) | 42/47 = 0.89 (0.77 to 0.95) | 40/40 = 1.00 (0.91 to 1.00) |
| Selected retrieval (hybrid + bge-reranker-base) | 42/47 = 0.89 (0.77 to 0.95) | 10/10 = 1.00 (0.72 to 1.00) | 45/45 = 1.00 (0.92 to 1.00) | 4/9 = 0.44 (0.19 to 0.73) | 42/47 = 0.89 (0.77 to 0.95) | 39/42 = 0.93 (0.81 to 0.98) |

Test split. Generator and judge: qwen3:8b (local, greedy, seed 0, thinking off). Intervals are Wilson 95%. Citation validity only checks that a cited id was in the context, not that it supports the claim.
<!-- results:gen:end -->

What this shows, and what it does not:

- Better retrieval did not change the share of answers judged correct (42 of 47 for both systems). When the gold passage was in context, the model answered correctly almost every time.
- The model answered about half of the unanswerable questions (5 of 9, for both systems) instead of saying "not in the documents". The prompt asks it to abstain; a small local model often does not. This is the clearest weakness in the end-to-end result.
- An answer can be right and unsupported: for one paraphrase question (`para11`) retrieval found nothing relevant, and the model still gave the correct answer, citing an unrelated page. Valid citations only mean the cited id was in the context.
- The judge is `qwen3:8b` itself. Against 30 reference labels, made by comparing each answer with the gold answer (not assigned by a person), it agreed on 28 and had Cohen's kappa 0.63. Both disagreements were cases where the judge accepted a wrong answer, so the judged-correct rates are probably a little generous. Labels are in `data/judge_labels.json`.
- Nine unanswerable questions and ten numeric questions are too few for firm rates; read the intervals.

## How it works

```
manual pages -> markdown -> chunker (4 strategies) -> chunks (character spans of the source pages)
chunks -> bge embeddings -> FAISS exact index          (dense)
chunks -> BM25 index with identifier-aware tokenizer   (sparse)
question -> dense top 50 + BM25 top 50 -> reciprocal rank fusion -> top 20 -> cross-encoder -> top 5 -> local model -> answer with citations
```

Gold labels are character spans in the source pages, and a chunk counts as relevant when it covers at least half of the span, so every chunking strategy is scored against the same questions. The design notes and the hypotheses written before the runs are in [docs/DESIGN.md](docs/DESIGN.md).

## Quick start

Requires [uv](https://docs.astral.sh/uv/). Python 3.13 is installed by uv.

```bash
uv sync
uv run pytest -q                                # unit tests, no downloads needed
uv run python scripts/fetch_corpus.py           # downloads the manual pages (about 300 files, one request per 0.4 s)
uv run python scripts/run_grid.py               # all configurations on all questions (about an hour on a laptop)
uv run python scripts/build_report.py           # rebuilds the tables above and the chart
uv run python -m docsragbench "What is the default value of work_mem?"   # needs Ollama and qwen3:8b for the answer
```

The corpus is fetched, not stored here: the pages are published under the PostgreSQL Licence and `data/corpus_manifest.json` records the source, the date and a SHA-256 of every page. A made-up fixture corpus (`tests/fixtures/`) lets the tests and continuous integration run without any download.

## What is in the repository

| Path | Contents |
| --- | --- |
| `src/docsragbench/` | chunkers, BM25, FAISS retrieval, fusion, re-ranking, metrics, answer checks |
| `data/questions.jsonl` | the 88 labelled questions (gold spans as page, start and end) |
| `scripts/` | corpus fetch, question sampling and building, experiment grid, report builder, failure listing, publish check |
| `results/` | one folder per configuration: `results.json` per question, `run_meta.json` with versions and the date |
| `docs/` | design and hypotheses, limitations, failure analysis |
| `tests/` | unit tests with a deterministic fake embedder, and a fixture corpus |

Result tables in this file are generated from `results/` and checked in continuous integration (`scripts/build_report.py --check`), so they cannot drift from the data.

## Limits

Small question set, questions generated from sampled passages and not reviewed by a person, one corpus, small local models, one laptop. Read [docs/LIMITATIONS.md](docs/LIMITATIONS.md) before drawing any conclusion from the tables.

## Licence

MIT, see [LICENSE](LICENSE). The PostgreSQL documentation is not part of this repository; it has its own licence (the PostgreSQL Licence).
