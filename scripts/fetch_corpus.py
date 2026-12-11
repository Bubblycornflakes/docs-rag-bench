"""Download a pinned selection of the PostgreSQL 17 documentation and convert it to markdown.

    uv run python scripts/fetch_corpus.py

Pages are fetched politely (one request per 0.4 s) from https://www.postgresql.org/docs/17/, cached as raw HTML under data/raw/
and converted to data/corpus/<page>.md. A manifest with the SHA-256 of every raw page is written to data/corpus_manifest.json.
The documentation is published under the PostgreSQL Licence (https://www.postgresql.org/docs/17/legalnotice.html). The pages are not
committed to this repository: this script fetches them.
"""
import hashlib
import json
import re
import sys
import time
import urllib.request
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from docsragbench import htmlmd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://www.postgresql.org/docs/17/"
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "corpus"
# Chapter index pages. Every page linked from one of them (same directory, .html) is included.
SEEDS = ["indexes.html", "performance-tips.html", "runtime-config.html", "sql-commands.html", "mvcc.html", "maintenance.html",
         "backup.html", "wal.html", "monitoring.html", "ddl.html", "queries.html", "high-availability.html", "planner-stats-details.html"]
EXCLUDE = {"index.html", "legalnotice.html", "bookindex.html", "sql-reference.html", "reference.html"}


def get(page):
    path = RAW / page
    if path.exists():
        return path.read_bytes()
    time.sleep(0.4)
    req = urllib.request.Request(BASE + page, headers={"User-Agent": "docs-rag-bench corpus fetcher (research)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    RAW.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def links(html):
    body = html.decode("utf-8", "replace")
    start = body.find('id="docContent"')
    return {m for m in re.findall(r'href="([a-z0-9-]+\.html)(?:#[^"]*)?"', body[start:])}


def main():
    pages = {}
    for seed in SEEDS:
        pages[seed] = None
        for link in sorted(links(get(seed))):
            if link not in EXCLUDE:
                pages[link] = None
    names = sorted(p for p in pages if p not in EXCLUDE)
    print(f"{len(names)} pages")
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = dict(source=BASE, licence="PostgreSQL Licence", licence_url=BASE + "legalnotice.html", fetched=str(date.today()), pages={})
    words = 0
    for i, page in enumerate(names, 1):
        raw = get(page)
        try:
            title, md = htmlmd.convert(raw.decode("utf-8", "replace"))
        except ValueError:
            print("skipped (no content block):", page)
            continue
        (OUT / page.replace(".html", ".md")).write_text(md, encoding="utf-8")
        manifest["pages"][page] = dict(sha256=hashlib.sha256(raw).hexdigest(), title=title, words=len(md.split()))
        words += len(md.split())
        if i % 50 == 0:
            print(i, "pages,", words, "words")
    manifest["total_words"] = words
    (ROOT / "data" / "corpus_manifest.json").write_text(json.dumps(manifest, indent=1))
    print("done:", len(manifest["pages"]), "pages,", words, "words")


if __name__ == "__main__":
    main()
