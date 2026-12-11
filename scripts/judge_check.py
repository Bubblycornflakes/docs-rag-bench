"""Check the small-model judge against labels.

    uv run python scripts/judge_check.py sample    # print 30 answers to label (seeded sample over both systems)
    uv run python scripts/judge_check.py score     # compare data/judge_labels.json with the judge's verdicts

Labels are in data/judge_labels.json as {"<system>:<question id>": true|false}, true when the answer states the same facts as the gold
answer. The labels in this repository were made by comparing each answer with the gold answer and the gold passage; they were
not assigned by a person. Agreement with them says how far the judge can be trusted as a reader, nothing more.
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from docsragbench import generate, questions  # noqa: E402

LABELS = ROOT / "data" / "judge_labels.json"


def pool():
    qs = {q["id"]: q for q in questions.load()}
    rows = []
    for system in ("baseline", "selected"):
        d = json.loads((ROOT / "results" / f"gen_{system}" / "results.json").read_text())
        rows += [(system, r, qs[r["id"]]) for r in d["rows"] if r["type"] != "unanswerable"]
    return rows


def main(cmd):
    rows = pool()
    random.Random(11).shuffle(rows)
    sample = rows[:30]
    if cmd == "sample":
        for system, r, q in sample:
            print(f"--- {system}:{q['id']}\nQ: {q['question']}\nGOLD: {q['gold_answer']}\nANSWER: {r['answer']}\nJUDGE: {r.get('judge_correct')}\n")
        return
    labels = json.loads(LABELS.read_text())
    mine, judge = [], []
    for system, r, q in sample:
        key = f"{system}:{q['id']}"
        mine.append(bool(labels[key]))
        judge.append(bool(r.get("judge_correct")))
    agree = sum(a == b for a, b in zip(mine, judge))
    print(f"agreement {agree}/{len(mine)}; kappa {generate.cohens_kappa(mine, judge):.2f}; labelled correct {sum(mine)}, judge correct {sum(judge)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sample")
