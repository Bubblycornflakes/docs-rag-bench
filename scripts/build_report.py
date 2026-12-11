"""Build result tables and charts from results/*/results.json and put the tables into README.md between markers.

    uv run python scripts/build_report.py           # rewrite README tables and docs/img charts
    uv run python scripts/build_report.py --check   # exit 1 if README tables are out of date (used by CI)

Every choice (selected chunker, fusion weight, re-ranker setting) is made from dev questions only. Tables report test questions.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from docsragbench import metrics  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS, README, IMG = ROOT / "results", ROOT / "README.md", ROOT / "docs" / "img"
KS = ("recall@1", "recall@3", "recall@5", "recall@10", "recall@20")
TYPE_ORDER = ["lookup", "numeric", "paraphrase", "exact_term", "two_passage"]
BASELINE = "fixed512_o15__bge-small__dense"


def load_runs(root=RESULTS):
    runs = {}
    for p in sorted(Path(root).glob("*/results.json")):
        if p.parent.name.startswith("gen_"):
            continue
        d = json.loads(p.read_text())
        runs[p.parent.name] = d
    return runs


def rows_for(run, split):
    return [r for r in run["rows"] if r["split"] == split]


def vals(run, split, metric):
    return [r["metrics"][metric] for r in rows_for(run, split)]


def mean(run, split, metric):
    v = vals(run, split, metric)
    return float(np.mean(v)) if v else float("nan")


def fmt(ci):
    return f"{ci['mean']:.2f} ({ci['low']:.2f} to {ci['high']:.2f})"


def cell(run, split, metric):
    return fmt(metrics.bootstrap_ci(vals(run, split, metric)))


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def pick(runs, split, prefix_filter, metric="mrr@10"):
    """Name of the best run (on `split`) among runs whose config satisfies the filter."""
    best = [(mean(r, split, metric), n) for n, r in runs.items() if prefix_filter(r["config"])]
    return max(best)[1] if best else None


def choices(runs):
    """Selections made on dev only."""
    c = {}
    c["chunker"] = pick(runs, "dev", lambda g: g["mode"] == "hybrid_rrf" and g["embedder"] == "bge-small" and "reranker" not in g)
    c["chunker"] = runs[c["chunker"]]["config"]["chunker"] if c["chunker"] else None
    c["weighted"] = pick(runs, "dev", lambda g: g["mode"] == "hybrid_weighted" and g["chunker"] == c["chunker"])
    c["rerank"] = pick(runs, "dev", lambda g: g["mode"] == "hybrid_rerank" and g["chunker"] == c["chunker"])
    return c


def find(runs, **want):
    for n, r in runs.items():
        g = r["config"]
        if all(g.get(k) == v for k, v in want.items()) and (("weight" not in g) or "weight" in want):
            if want.get("mode") == "hybrid_rerank" and not all(k in want for k in ("reranker", "depth")):
                continue
            return n
    return None


def headline(runs, ch):
    ck = ch["chunker"]
    systems = [("Dense baseline (fixed 512, 15% overlap, bge-small)", BASELINE),
               (f"BM25 ({ck})", f"{ck}__none__bm25"),
               (f"Dense ({ck}, bge-small)", f"{ck}__bge-small__dense"),
               (f"Hybrid RRF ({ck}, bge-small)", f"{ck}__bge-small__hybrid_rrf"),
               ("Hybrid weighted fusion (weight selected on dev)", ch["weighted"]),
               ("Hybrid RRF + cross-encoder (re-ranker setting selected on dev)", ch["rerank"])]
    base = runs.get(BASELINE)
    rows = []
    for label, name in systems:
        if name not in runs:
            continue
        r = runs[name]
        row = [label, cell(r, "test", "recall@5"), cell(r, "test", "mrr@10"), cell(r, "test", "ndcg@10")]
        if base is not None and name != BASELINE:
            d = metrics.paired_bootstrap(vals(r, "test", "mrr@10"), vals(base, "test", "mrr@10"))
            row.append(f"{d['mean']:+.2f} ({d['low']:+.2f} to {d['high']:+.2f}){'' if d['excludes_zero'] else ' (not clear)'}")
        else:
            row.append("reference")
        rows.append(row)
    n = len(rows_for(runs[BASELINE], "test")) if BASELINE in runs else 0
    return table(["System", "Recall@5", "MRR@10", "nDCG@10", "MRR@10 difference to baseline (paired)"], rows) + \
        f"\n\nTest split, {n} answerable questions. Values are means with 95% bootstrap intervals over questions."


def chunking_table(runs):
    cols = [("BM25", "none__bm25"), ("Dense", "bge-small__dense"), ("Hybrid RRF", "bge-small__hybrid_rrf"),
            ("Hybrid + MiniLM re-rank", "bge-small__hybrid_rerank__minilm-ce__d20")]
    chunkers = sorted({r["config"]["chunker"] for r in runs.values()})
    rows = []
    for ck in chunkers:
        row = [ck, next((r["config"].get("n_chunks", "") for r in []), "")]
        row = [ck]
        for _, suffix in cols:
            r = runs.get(f"{ck}__{suffix}")
            row.append(cell(r, "test", "recall@5") if r else "")
        rows.append(row)
    return table(["Chunking"] + [f"{c} Recall@5" for c, _ in cols], rows) + "\n\nTest split. Recall@5 with 95% intervals."


def embedder_table(runs, ch):
    ck = ch["chunker"]
    rows = []
    for e in ("minilm", "bge-small", "bge-base"):
        r = runs.get(f"{ck}__{e}__dense")
        if r:
            rows.append([e, cell(r, "test", "recall@5"), cell(r, "test", "mrr@10")])
    return table(["Embedding model (dense only)", "Recall@5", "MRR@10"], rows) + f"\n\nTest split, chunking {ck}."


def rerank_table(runs, ch):
    ck = ch["chunker"]
    rows = []
    hy = runs.get(f"{ck}__bge-small__hybrid_rrf")
    if hy:
        rows.append(["none (hybrid RRF)", "", cell(hy, "test", "recall@5"), cell(hy, "test", "mrr@10"), "reference"])
    for n, r in sorted(runs.items()):
        g = r["config"]
        if g["chunker"] == ck and g["mode"] == "hybrid_rerank":
            d = metrics.paired_bootstrap(vals(r, "test", "mrr@10"), vals(hy, "test", "mrr@10")) if hy else None
            diff = f"{d['mean']:+.2f} ({d['low']:+.2f} to {d['high']:+.2f}){'' if d['excludes_zero'] else ' (not clear)'}" if d else ""
            rows.append([g["reranker"], g["depth"], cell(r, "test", "recall@5"), cell(r, "test", "mrr@10"), diff])
    return table(["Re-ranker", "Candidates re-ranked", "Recall@5", "MRR@10", "MRR@10 difference to hybrid RRF (paired)"], rows) + f"\n\nTest split, chunking {ck}."


def type_table(runs, ch):
    ck = ch["chunker"]
    systems = [("BM25", f"{ck}__none__bm25"), ("Dense", f"{ck}__bge-small__dense"), ("Hybrid RRF", f"{ck}__bge-small__hybrid_rrf"),
               ("+ re-rank", ch["rerank"])]
    rows = []
    for t in TYPE_ORDER:
        n = sum(1 for r in rows_for(runs[systems[0][1]], "test") if r["type"] == t) if systems[0][1] in runs else 0
        row = [f"{t} (n={n})"]
        for _, name in systems:
            r = runs.get(name)
            v = [x["metrics"]["recall@5"] for x in rows_for(r, "test") if x["type"] == t] if r else []
            row.append(f"{np.mean(v):.2f}" if v else "")
        rows.append(row)
    return table(["Question type"] + [f"{s} Recall@5" for s, _ in systems], rows) + "\n\nTest split. Few questions per type: read these as hints, not results."


def dev_table(runs, ch):
    ck = ch["chunker"]
    rows = []
    for label, name in [("Selected chunker", None)]:
        pass
    fam = [(n, r) for n, r in runs.items() if r["config"]["chunker"] == ck and r["config"]["mode"] == "hybrid_weighted"]
    for n, r in sorted(fam):
        rows.append([f"weighted fusion, dense weight {r['config']['weight']}", f"{mean(r, 'dev', 'mrr@10'):.3f}", f"{mean(r, 'dev', 'recall@5'):.3f}"])
    rr = runs.get(f"{ck}__bge-small__hybrid_rrf")
    if rr:
        rows.append(["RRF (k=60)", f"{mean(rr, 'dev', 'mrr@10'):.3f}", f"{mean(rr, 'dev', 'recall@5'):.3f}"])
    chunk_rows = []
    for c in sorted({r["config"]["chunker"] for r in runs.values()}):
        r = runs.get(f"{c}__bge-small__hybrid_rrf")
        if r:
            chunk_rows.append([c, f"{mean(r, 'dev', 'mrr@10'):.3f}", f"{mean(r, 'dev', 'recall@5'):.3f}"])
    return ("Chunker selection (hybrid RRF, bge-small, dev):\n\n" + table(["Chunking", "MRR@10", "Recall@5"], chunk_rows) +
            "\n\nFusion choice (dev):\n\n" + table(["Fusion", "MRR@10", "Recall@5"], rows))


def wil(k, n):
    w = metrics.wilson(k, n)
    return f"{k}/{n} = {w['rate']:.2f} ({w['low']:.2f} to {w['high']:.2f})" if n else "n/a"


def gen_table(runs, ch, root=RESULTS):
    out = {}
    for label in ("baseline", "selected"):
        path = Path(root) / f"gen_{label}" / "results.json"
        if path.exists():
            out[label] = json.loads(path.read_text())
    if not out:
        return "Answer generation has not been run."
    names = {"baseline": "Baseline retrieval (dense, fixed 512, bge-small)", "selected": "Selected retrieval (hybrid + bge-reranker-base)"}
    rows = []
    for label, d in out.items():
        r = d["rows"]
        ans = [x for x in r if x["type"] != "unanswerable"]
        unans = [x for x in r if x["type"] == "unanswerable"]
        num = [x for x in r if x["type"] == "numeric"]
        non_abs = [x for x in ans if not x["checks"]["abstained"]]
        ctx = [x for x in ans if x["checks"]["gold_in_context"]]
        rows.append([names[label],
                     wil(sum(x["checks"]["gold_in_context"] for x in ans), len(ans)),
                     wil(sum(bool(x["checks"]["numeric_match"]) for x in num), len(num)),
                     wil(sum(x["checks"]["citations_valid"] for x in non_abs), len(non_abs)),
                     wil(sum(x["checks"]["abstained"] for x in unans), len(unans)),
                     wil(sum(bool(x.get("judge_correct")) for x in ans), len(ans)),
                     wil(sum(bool(x.get("judge_correct")) for x in ctx), len(ctx))])
    cfg = next(iter(out.values()))["config"]
    return (table(["System", "Gold passage in the 5 chunks given to the model", "Numeric answers matching the gold number",
                   "Answers whose citations all exist in the context", "Unanswerable questions correctly declined",
                   "Judged correct, all answerable (weak judge)", "Judged correct when the gold passage was in context"], rows)
            + f"\n\nTest split. Generator and judge: {cfg['model']} (local, greedy, seed 0, thinking off). Intervals are Wilson 95%. "
              "Citation validity only checks that a cited id was in the context, not that it supports the claim.")


def charts(runs, ch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    IMG.mkdir(parents=True, exist_ok=True)
    ck = ch["chunker"]
    systems = [("Dense baseline (fixed 512)", BASELINE), ("BM25", f"{ck}__none__bm25"), ("Dense", f"{ck}__bge-small__dense"),
               ("Hybrid RRF", f"{ck}__bge-small__hybrid_rrf"), ("Hybrid + re-rank", ch["rerank"])]
    fig, ax = plt.subplots(figsize=(7, 4))
    ks = [1, 3, 5, 10, 20]
    for label, name in systems:
        r = runs.get(name)
        if r:
            ax.plot(ks, [mean(r, "test", f"recall@{k}") for k in ks], marker="o", label=label)
    ax.set_xlabel("k (chunks returned)")
    ax.set_ylabel("Recall@k (test)")
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels(ks)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(IMG / "recall_at_k.png", dpi=140)
    plt.close(fig)


BLOCKS = {"headline": lambda r, c: headline(r, c), "chunking": lambda r, c: chunking_table(r), "embedders": embedder_table,
          "rerank": rerank_table, "bytype": type_table, "dev": dev_table, "gen": lambda r, c: gen_table(r, c)}


def replace_block(text, name, body):
    pat = re.compile(rf"(<!-- results:{name}:start -->\n).*?(\n<!-- results:{name}:end -->)", re.S)
    if not pat.search(text):
        return text, False
    return pat.sub(lambda m: m.group(1) + body + m.group(2), text), True


def main(check=False):
    runs = load_runs()
    if not runs:
        sys.exit("no results in results/")
    ch = choices(runs)
    text = README.read_text()
    new = text
    for name, fn in BLOCKS.items():
        new, _ = replace_block(new, name, fn(runs, ch))
    if check:
        if new != text:
            print("README result tables are out of date. Run: uv run python scripts/build_report.py")
            sys.exit(1)
        print("README tables match results/")
        return
    README.write_text(new)
    charts(runs, ch)
    print("selected on dev:", ch)


if __name__ == "__main__":
    main("--check" in sys.argv)
