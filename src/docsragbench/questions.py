"""The labelled question set: loading, locating gold spans in the corpus, and validation."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
QUESTIONS = ROOT / "data" / "questions.jsonl"
TYPES = ("lookup", "numeric", "paraphrase", "exact_term", "two_passage", "unanswerable")
SPLITS = ("dev", "test")


def load(path=None):
    path = Path(path) if path else QUESTIONS
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def validate(questions, docs, require_sizes=None):
    """Return a list of problems (empty when the file is valid). `docs` is the list from corpus.load()."""
    by_id = {d.id: d.text for d in docs}
    problems, seen = [], set()
    for q in questions:
        qid = q.get("id", "?")
        if qid in seen:
            problems.append(f"{qid}: duplicate id")
        seen.add(qid)
        if q.get("type") not in TYPES:
            problems.append(f"{qid}: bad type {q.get('type')}")
        if q.get("split") not in SPLITS:
            problems.append(f"{qid}: bad split {q.get('split')}")
        if not q.get("question", "").strip().endswith("?"):
            problems.append(f"{qid}: question must end with a question mark")
        if not q.get("gold_answer", "").strip():
            problems.append(f"{qid}: empty gold_answer")
        spans = q.get("gold_spans", [])
        if q.get("type") == "unanswerable":
            if spans:
                problems.append(f"{qid}: unanswerable question has spans")
            continue
        if not spans:
            problems.append(f"{qid}: no gold spans")
        if q.get("type") == "two_passage" and len(spans) < 2:
            problems.append(f"{qid}: two_passage needs two spans")
        for s in spans:
            text = by_id.get(s["doc"])
            if text is None:
                problems.append(f"{qid}: unknown doc {s['doc']}")
            elif not (0 <= s["start"] < s["end"] <= len(text)) or not text[s["start"]:s["end"]].strip():
                problems.append(f"{qid}: span out of range or empty in {s['doc']}")
            elif len(text[s["start"]:s["end"]]) > 1200:
                problems.append(f"{qid}: span longer than 1200 characters (gold must be minimal)")
    if require_sizes:
        counts = Counter(q["split"] for q in questions)
        for split, n in require_sizes.items():
            if counts.get(split, 0) != n:
                problems.append(f"split {split} has {counts.get(split, 0)} questions, expected {n}")
    return problems


def answerable(questions):
    return [q for q in questions if q["type"] != "unanswerable"]
