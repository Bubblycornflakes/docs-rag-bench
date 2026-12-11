"""Load the markdown corpus and the fixture corpus."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
CORPUS_DIR = ROOT / "data" / "corpus"
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "corpus"


@dataclass(frozen=True)
class Document:
    id: str       # file stem, for example "sql-createindex"
    title: str
    text: str


def load(directory=None):
    """All markdown documents in a folder, sorted by id. Text is read exactly as stored, so character offsets are stable."""
    directory = Path(directory) if directory else CORPUS_DIR
    files = sorted(directory.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"No corpus in {directory}. Run: uv run python scripts/fetch_corpus.py")
    docs = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        first = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.startswith("#")), path.stem)
        docs.append(Document(path.stem, first, text))
    return docs
