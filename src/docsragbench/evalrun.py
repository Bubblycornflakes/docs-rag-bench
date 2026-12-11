"""Run a retrieval configuration over a set of questions and write results. Results are written by code, never edited by hand."""
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .metrics import question_metrics

RESULTS = Path(__file__).resolve().parent.parent.parent / "results"


def evaluate(retriever, questions, top_k=20):
    """Per-question ranked chunk ids, metrics and latency for the answerable questions."""
    rows = []
    for q in questions:
        if q["type"] == "unanswerable":
            continue
        t0 = time.perf_counter()
        ranked = retriever.retrieve(q["question"], top_k)
        latency = time.perf_counter() - t0
        rows.append(dict(id=q["id"], type=q["type"], split=q["split"], ranked=[c.id for c in ranked],
                         metrics=question_metrics(ranked, q["gold_spans"]), latency_s=round(latency, 4)))
    return rows


def run_meta(extra=None):
    def v(p):
        try:
            return version(p)
        except PackageNotFoundError:
            return None
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=RESULTS.parent).stdout.strip() or None
    except OSError:
        commit = None
    meta = dict(date=datetime.now(timezone.utc).isoformat(timespec="seconds"), python=platform.python_version(),
                machine=f"{platform.system()} {platform.machine()}", git_commit=commit,
                libraries={p: v(p) for p in ("numpy", "faiss-cpu", "sentence-transformers", "torch")})
    meta.update(extra or {})
    return meta


def save(name, config, rows, extra_meta=None, root=None):
    folder = Path(root or RESULTS) / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.json").write_text(json.dumps(dict(config=config, rows=rows), indent=1))
    (folder / "run_meta.json").write_text(json.dumps(run_meta(extra_meta), indent=1))
    return folder


def load(name, root=None):
    return json.loads((Path(root or RESULTS) / name / "results.json").read_text())
