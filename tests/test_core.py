import json
import math

import numpy as np
import pytest

from docsragbench import bm25, chunking, corpus, embed, metrics, questions, relevance, rerank, retrieval
from docsragbench.corpus import Document

FIX = corpus.FIXTURE_DIR


@pytest.fixture(scope="module")
def docs():
    return corpus.load(FIX)


# ---- chunkers ----
@pytest.mark.parametrize("name", list(chunking.STRATEGIES))
def test_chunk_text_is_exact_source_span(docs, name):
    for c in chunking.chunk_corpus(docs, name):
        d = next(x for x in docs if x.id == c.doc)
        assert c.text == d.text[c.start:c.end]
        assert c.text.strip() and c.index_text.strip()


def test_fixed_chunks_tile_without_overlap_and_respect_size():
    d = Document("x", "x", " ".join(f"w{i}" for i in range(1000)))
    chunks = chunking.fixed(d, size=100, overlap=0)
    assert len(chunks) == 10
    assert all(len(chunking.TOKEN.findall(c.text)) <= 100 for c in chunks)
    assert chunks[0].start == 0 and chunks[-1].end == len(d.text)
    assert all(a.end <= b.start for a, b in zip(chunks, chunks[1:]))


def test_fixed_overlap_size():
    d = Document("x", "x", " ".join(f"w{i}" for i in range(300)))
    chunks = chunking.fixed(d, size=100, overlap=20)
    first, second = chunks[0], chunks[1]
    shared = len(chunking.TOKEN.findall(d.text[second.start:first.end]))
    assert shared == 20


def test_heading_aware_keeps_small_sections_whole():
    text = "# A\n\nfirst para.\n\n## B\n\nsecond para.\n"
    chunks = chunking.heading_aware(Document("d", "A", text), max_tokens=50)
    assert [c.text for c in chunks] == ["# A\n\nfirst para.", "## B\n\nsecond para."]


def test_heading_aware_splits_large_section_on_paragraphs():
    paras = "\n\n".join(" ".join(["word"] * 40) for _ in range(6))
    chunks = chunking.heading_aware(Document("d", "T", "# T\n\n" + paras), max_tokens=100)
    assert len(chunks) >= 3
    assert all(len(chunking.TOKEN.findall(c.text)) <= 100 for c in chunks)


def test_sentence_window_indexes_one_sentence_returns_three():
    d = Document("d", "T", "One is here. Two is here. Three is here. Four is here.")
    chunks = chunking.sentence_window(d, window=1)
    assert chunks[1].index_text == "Two is here."
    assert chunks[1].text == "One is here. Two is here. Three is here."
    assert chunks[0].text == "One is here. Two is here."


# ---- relevance ----
def test_covers_half_rule_and_document_match():
    c = chunking.Chunk("d#0", "d", "t", 100, 200, "", "")
    assert relevance.covers(c, dict(doc="d", start=150, end=250))          # exactly half
    assert not relevance.covers(c, dict(doc="d", start=151, end=251))      # just under half
    assert not relevance.covers(c, dict(doc="other", start=100, end=200))
    assert relevance.covers(c, dict(doc="d", start=120, end=180))          # span inside chunk
    assert not relevance.covers(c, dict(doc="d", start=300, end=300))      # empty span


# ---- metrics ----
def _chunk(i, start, end, doc="d"):
    return chunking.Chunk(f"{doc}#{i}", doc, "t", start, end, "", "")


def test_metrics_hand_computed():
    spans = [dict(doc="d", start=0, end=10), dict(doc="d", start=100, end=110)]
    ranked = [_chunk(0, 500, 600), _chunk(1, 0, 20), _chunk(2, 700, 800), _chunk(3, 95, 115)]
    m = metrics.question_metrics(ranked, spans)
    assert m["recall@1"] == 0.0 and m["recall@3"] == 0.5 and m["recall@5"] == 1.0
    assert m["mrr@10"] == pytest.approx(0.5)
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    ideal = 1 / math.log2(2) + 1 / math.log2(3)
    assert m["ndcg@10"] == pytest.approx(dcg / ideal)


def test_metrics_no_hit():
    m = metrics.question_metrics([_chunk(0, 500, 600)], [dict(doc="d", start=0, end=10)])
    assert m["recall@20"] == 0 and m["mrr@10"] == 0 and m["ndcg@10"] == 0


def test_bootstrap_and_paired():
    ci = metrics.bootstrap_ci([1, 1, 1, 1], seed=1)
    assert ci["mean"] == 1 and ci["low"] == 1 and ci["high"] == 1
    a, b = [1.0] * 30, [0.0] * 30
    assert metrics.paired_bootstrap(a, b)["excludes_zero"]
    rng = np.random.default_rng(0)
    x = rng.random(30)
    assert not metrics.paired_bootstrap(x, x + rng.normal(0, 0.01, 30) * 0)["excludes_zero"]


def test_wilson():
    w = metrics.wilson(5, 10)
    assert 0.2 < w["low"] < 0.5 < w["high"] < 0.8
    assert metrics.wilson(0, 0)["n"] == 0


# ---- fusion ----
def test_rrf_worked_example():
    fused = dict(retrieval.rrf([["a", "b", "c"], ["b", "c", "d"]], k=60))
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["a"] == pytest.approx(1 / 61)
    order = [i for i, _ in retrieval.rrf([["a", "b", "c"], ["b", "c", "d"]], k=60)]
    assert order == ["b", "c", "a", "d"]


def test_weighted_extremes():
    dense, sparse = [(1, 0.9), (2, 0.1)], [(2, 10.0), (3, 5.0)]
    assert retrieval.weighted(dense, sparse, 1.0)[0][0] == 1
    assert retrieval.weighted(dense, sparse, 0.0)[0][0] == 2


# ---- bm25 ----
def test_bm25_finds_identifier_and_parts():
    b = bm25.BM25(["the work_mem setting sets sort memory", "tables and rows", "memory for caching"])
    assert b.search("work_mem", 3)[0][0] == 0
    assert b.search("work", 3)[0][0] == 0
    assert bm25.tokenize("work_mem") == ["work_mem", "work", "mem"]


# ---- questions ----
def test_fixture_questions_are_valid(docs):
    qs = questions.load(FIX.parent / "questions.jsonl")
    assert questions.validate(qs, docs) == []


def test_validation_catches_bad_spans(docs):
    bad = [dict(id="a", type="lookup", split="dev", question="Why?", gold_answer="x", gold_spans=[dict(doc="lat-config", start=5, end=999999)])]
    assert any("out of range" in p for p in questions.validate(bad, docs))
    dup = [dict(id="a", type="unanswerable", split="dev", question="Why?", gold_answer="x", gold_spans=[])] * 2
    assert any("duplicate" in p for p in questions.validate(dup, docs))


# ---- end to end with fakes ----
def _pipeline(docs, mode, strategy="heading512"):
    chunks = chunking.chunk_corpus(docs, strategy)
    index = retrieval.Index(chunks, embed.HashEmbedder(), cache_dir=None) if mode != "bm25" else retrieval.Index(chunks)
    return retrieval.Retriever(index, mode, reranker=rerank.OverlapReranker() if mode == "hybrid_rerank" else None)


@pytest.mark.parametrize("mode", list(retrieval.MODES))
def test_pipeline_modes_find_the_answer(docs, mode, tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval, "CACHE_DIR", tmp_path)
    qs = questions.answerable(questions.load(FIX.parent / "questions.jsonl"))
    r = _pipeline(docs, mode)
    hits = 0
    for q in qs:
        ranked = r.retrieve(q["question"], 5)
        m = metrics.question_metrics(ranked, q["gold_spans"])
        hits += m["recall@5"] > 0
    assert hits >= 8, (mode, hits)


def test_sentence_window_results_are_deduplicated(docs, tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval, "CACHE_DIR", tmp_path)
    r = _pipeline(docs, "dense", "sentence_window")
    got = r.retrieve("page cache size default", 20)
    keys = [(c.doc, c.start, c.end) for c in got]
    assert len(keys) == len(set(keys))


def test_rerank_mode_requires_reranker(docs):
    index = retrieval.Index(chunking.chunk_corpus(docs, "fixed256"), embed.HashEmbedder())
    with pytest.raises(ValueError):
        retrieval.Retriever(index, "hybrid_rerank")


def test_results_roundtrip(docs, tmp_path, monkeypatch):
    from docsragbench import evalrun
    monkeypatch.setattr(retrieval, "CACHE_DIR", tmp_path)
    qs = questions.load(FIX.parent / "questions.jsonl")
    rows = evalrun.evaluate(_pipeline(docs, "bm25"), qs)
    assert len(rows) == len(qs) - 1          # the unanswerable question is skipped
    folder = evalrun.save("t", dict(mode="bm25"), rows, root=tmp_path)
    assert json.loads((folder / "run_meta.json").read_text())["python"]
    assert evalrun.load("t", root=tmp_path)["rows"][0]["id"] == rows[0]["id"]


# ---- generation checks ----
def test_numbers_and_match():
    from docsragbench import generate as g
    assert g.numbers("200 million transactions") == {2e8}
    assert g.numbers("about 1,500 rows and four workers") == {1500.0, 4.0}
    assert g.numeric_match("The default is 200,000,000 transactions.", "200 million transactions")
    assert not g.numeric_match("The default is 100 million.", "200 million transactions")
    assert not g.numeric_match("yes", "No number here")


def test_abstain_and_citations():
    from docsragbench import generate as g
    assert g.abstained("NOT IN THE DOCUMENTS")
    assert g.abstained("I cannot find this in the context.")
    assert not g.abstained("The default is 4MB [a#1].")
    assert g.cited_ids("see [lat-config#2] and [lat-indexes#10]") == ["lat-config#2", "lat-indexes#10"]


def test_check_answer_flags_invented_citation(docs):
    from docsragbench import generate as g
    chunks = chunking.chunk_corpus(docs, "heading512")[:3]
    q = dict(type="lookup", gold_answer="x", gold_spans=[dict(doc=chunks[0].doc, start=chunks[0].start, end=chunks[0].start + 20)])
    good = g.check_answer(f"Yes [{chunks[0].id}]", q, chunks)
    bad = g.check_answer("Yes [fake#99]", q, chunks)
    assert good["citations_valid"] and good["cites_gold"] and good["gold_in_context"]
    assert not bad["citations_valid"] and not bad["cites_gold"]


def test_kappa():
    from docsragbench import generate as g
    assert g.cohens_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert g.cohens_kappa([True, True, False, False], [True, False, True, False]) == 0.0


def test_stub_client_pipeline(docs):
    from docsragbench import generate as g
    chunks = chunking.chunk_corpus(docs, "heading512")[:2]
    out = g.StubClient().chat(g.build_messages("What?", chunks))
    assert g.cited_ids(out) == [chunks[0].id]
