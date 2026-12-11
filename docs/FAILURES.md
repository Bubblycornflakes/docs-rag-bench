# Failure analysis

System analysed: fixed 256-token chunks, bge-small embeddings, BM25 and dense search fused with reciprocal rank fusion, the top 20 re-ranked with `bge-reranker-base`, top 5 kept. This is the configuration chosen on the dev questions. It missed part of a gold span in its top 5 for 7 of the 47 answerable test questions. Causes below were assigned by reading each case (`scripts/failure_cases.py` prints them). The question set is small, so these counts describe this sample, not a general rate.

| Cause | Questions | Cases |
| --- | --- | --- |
| Vocabulary mismatch (question uses everyday words, page uses the technical term) | 4 | para03, para11, para12, para13 |
| Two-passage question where one of the two passages is missing | 2 | two_07, two_08 |
| Gold label is not the only correct source (same fact stated on another page) | 1 | nume13 |

All four vocabulary-mismatch cases are paraphrase questions, the type the question set contains to test exactly this. Lookup and exact-term questions had no misses.

## Worked cases

**para11 (vocabulary mismatch, nothing relevant even in the top 20).** Question: "If I attach a note to a database object twice, what is kept afterwards?" Gold: the `COMMENT` page, "Only one comment string is stored for each object. Issuing a new `COMMENT` command for the same object replaces the existing comment." The question never says "comment". The system returned `SAVEPOINT`, a configuration-units page and the `WHERE` clause. Neither BM25 (no shared word) nor the embedding model linked "note" to `COMMENT`.

**para13 (vocabulary mismatch).** Question: "Who is allowed to switch their effective identity to a given role?" Gold: `SET ROLE`, "The current session user must have the `SET` option for the specified `role_name`...". Retrieved: `ALTER PROCEDURE` and `CREATE ROLE` chunks, which mention roles and switching but not the rule asked about. The right page was not in the top 20 at all.

**para12 (right page, wrong passage).** Question: "How does an insert-or-update-on-clash statement appear to subscribers of a logical replication feed?" The top result was in the right page (`CREATE PUBLICATION`) but was the chunk describing the `publish` parameter, while the answer sits in a different passage on that page. The gold passage was inside the top 20 (Recall@20 is 1.0) and the re-ranker did not lift it into the top 5. "Insert-or-update-on-clash" stands for `INSERT ... ON CONFLICT`, which appears in the gold passage only as "the operation that results from the command".

**para03 (vocabulary mismatch and a gold span that depends on its neighbours).** Question: "Can I give my own table column the same name as one of the built-in hidden ones if I wrap the name in double quotes?" Gold: "quoting a name will not allow you to escape these restrictions." That sentence is only meaningful with the sentence before it (the list of reserved system column names). On its own it contains no useful words. This is partly a flaw of the label: a minimal gold span can be too small to be findable.

**two_07 and two_08 (one of two passages missing).** Both questions need two sentences from the same page. The system returned the page's chunks, so the page was found, but a 256-token chunk window and a top-5 cut-off did not cover both sentences. Recall for these questions is 0.5 each by construction (one of two spans covered).

**nume13 (the label, not the system).** Question: "What is the default maximum WAL size that triggers a checkpoint?" Gold: a sentence in the `WAL configuration` page, "The default settings are 5 minutes and 1 GB, respectively." The system returned the `max_wal_size` entry of the configuration chapter, which says "The default is 1 GB." That is a correct answer source. The question was written from the first page, so the metric scores it as a miss. The test labels were not changed after the results were seen; this case is counted as a miss in every table.

## What this suggests, and does not

- Retrieval over exact terms worked well for every system. The weak spot in this question set is paraphrase. The two best ways to test an improvement here would be query rewriting (turn "attach a note" into "comment") or a larger embedding model, and neither was tried.
- Because gold labels were drafted from a passage, they favour systems that match the passage's wording. The paraphrase questions reduce this bias but with eight test questions they cannot measure it well.
- One in seven misses here is a label problem. With 47 questions, a handful of label problems is enough to move a headline number by a few points.
