"""Merge drafted questions into data/questions.jsonl: locate each gold span in the corpus by exact string search, check the draft
for problems, assign ids and a stratified dev/test split with a fixed seed.

    uv run python scripts/build_questions.py data/drafts/*.jsonl

Drafts were written from sampled passages (see scripts/sample_passages.py). A span that is not an exact, unique substring of its
document is rejected, not guessed.
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from docsragbench import corpus, questions  # noqa: E402

DEV_SHARE, SEED = 0.35, 20261211
# Drafts removed by hand after reading them, with the reason. para11 restates exac05 (same gold passage, same fact).
EXCLUDE = {"para11": "duplicate of exac05"}
STOP = set("a an the of to in is are be it its for on or and by with as at from that this which what how does do can when if not".split())


def words(text):
    return {w for w in re.findall(r"[a-z0-9_]+", text.lower()) if w not in STOP and len(w) > 2}


def main(paths):
    docs = {d.id: d.text for d in corpus.load()}
    kept, rejected = [], []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if d["qid"] in EXCLUDE:
                rejected.append((d["qid"], EXCLUDE[d["qid"]]))
                continue
            spans, why = [], None
            for s in d.get("spans", []):
                text = docs.get(s["doc"], "")
                n = text.count(s["span_text"]) if s["span_text"].strip() else 0
                if n == 0:
                    why = f"span not found in {s['doc']}"
                    break
                if n > 1:
                    why = f"span occurs {n} times in {s['doc']}"
                    break
                start = text.index(s["span_text"])
                spans.append(dict(doc=s["doc"], start=start, end=start + len(s["span_text"])))
            if why is None and d["type"] != "unanswerable" and not spans:
                why = "no spans"
            if why is None and d["type"] == "two_passage" and len({(s["doc"], s["start"]) for s in spans}) < 2:
                why = "two_passage spans collapse"
            if why:
                rejected.append((d["qid"], why))
                continue
            kept.append(dict(type=d["type"], question=d["question"].strip(), gold_answer=d["gold_answer"].strip(), gold_spans=spans,
                             notes=d.get("notes", ""), _draft=d["qid"]))
    # near-duplicate questions
    drop = set()
    for i, a in enumerate(kept):
        for b in kept[i + 1:]:
            wa, wb = words(a["question"]), words(b["question"])
            if wa and wb and len(wa & wb) / len(wa | wb) > 0.7:
                drop.add(b["_draft"])
                rejected.append((b["_draft"], f"near duplicate of {a['_draft']}"))
    kept = [q for q in kept if q["_draft"] not in drop]
    rng = random.Random(SEED)
    by_type = defaultdict(list)
    for q in kept:
        by_type[q["type"]].append(q)
    for t in sorted(by_type):
        qs = by_type[t]
        rng.shuffle(qs)
        n_dev = round(len(qs) * DEV_SHARE)
        for i, q in enumerate(qs):
            q["split"] = "dev" if i < n_dev else "test"
    out, counters = [], Counter()
    for q in sorted(kept, key=lambda q: (q["type"], q["_draft"])):
        counters[q["type"]] += 1
        q["id"] = f"{q['type'][:4]}{counters[q['type']]:02d}"
        q.pop("_draft")
        out.append(dict(id=q["id"], type=q["type"], split=q["split"], question=q["question"], gold_answer=q["gold_answer"],
                        gold_spans=q["gold_spans"], notes=q["notes"]))
    problems = questions.validate(out, corpus.load())
    Path("data/questions.jsonl").write_text("\n".join(json.dumps(q) for q in out) + "\n")
    print(f"{len(out)} questions kept, {len(rejected)} rejected")
    print("by type:", dict(Counter(q["type"] for q in out)), "by split:", dict(Counter(q["split"] for q in out)))
    for r in rejected:
        print("  rejected", *r)
    if problems:
        print("VALIDATION PROBLEMS:")
        print("\n".join(problems))
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
