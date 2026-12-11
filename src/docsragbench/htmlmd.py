"""Convert one PostgreSQL documentation HTML page to markdown, keeping headings, code, lists, definition lists and tables."""
import re

from bs4 import BeautifulSoup, NavigableString, Tag

SKIP_CLASSES = {"navheader", "navfooter", "toc", "sidebar", "docs-version", "feedback"}


def _inline(node):
    """Text of a node with code spans marked, whitespace collapsed."""
    out = []
    for child in node.children:
        if isinstance(child, NavigableString):
            out.append(str(child))
        elif isinstance(child, Tag):
            if child.name in ("code", "tt", "span") and "literal" in " ".join(child.get("class", [])) or child.name == "code":
                out.append("`" + re.sub(r"\s+", " ", child.get_text()).strip() + "`")
            elif child.name == "br":
                out.append(" ")
            elif child.name in ("script", "style"):
                continue
            else:
                out.append(_inline(child))
    return re.sub(r"[ \t\r\n]+", " ", "".join(out))


def _table(tag):
    rows = []
    for tr in tag.find_all("tr"):
        cells = [re.sub(r"\s+", " ", c.get_text()).strip().replace("|", "/") for c in tr.find_all(["th", "td"])]
        if cells:
            rows.append("| " + " | ".join(cells) + " |")
    if len(rows) > 1:
        cols = rows[0].count("|") - 1
        rows.insert(1, "|" + " --- |" * cols)
    return "\n".join(rows)


def _block(tag, out, depth=0):
    for child in tag.children:
        if isinstance(child, NavigableString):
            text = str(child).strip()
            if text:
                out.append(text)
            continue
        if not isinstance(child, Tag):
            continue
        classes = set(child.get("class", []))
        if classes & SKIP_CLASSES or child.name in ("script", "style", "nav"):
            continue
        name = child.name
        if re.fullmatch(r"h[1-6]", name):
            out.append("\n" + "#" * int(name[1]) + " " + _inline(child).strip().lstrip("0123456789. ").strip() + "\n")
        elif name == "p":
            out.append(_inline(child).strip() + "\n")
        elif name == "pre":
            out.append("\n```\n" + child.get_text().strip("\n") + "\n```\n")
        elif name in ("ul", "ol"):
            for i, li in enumerate(child.find_all("li", recursive=False), 1):
                mark = "-" if name == "ul" else f"{i}."
                inner = []
                _block(li, inner, depth + 1)
                out.append("  " * depth + mark + " " + " ".join(x.strip() for x in inner if x.strip()))
            out.append("")
        elif name == "dl":
            for el in child.find_all(["dt", "dd"], recursive=False):
                if el.name == "dt":
                    out.append("\n**" + _inline(el).strip() + "**")
                else:
                    inner = []
                    _block(el, inner, depth)
                    out.append("\n".join(x for x in inner if x.strip()))
            out.append("")
        elif name == "table":
            out.append("\n" + _table(child) + "\n")
        elif name in ("div", "section", "blockquote", "dd", "li", "span", "article", "main"):
            _block(child, out, depth)
        else:
            text = _inline(child).strip()
            if text:
                out.append(text)


def convert(html):
    """Return (title, markdown) for a PostgreSQL docs page. Raises ValueError if the content block is missing."""
    soup = BeautifulSoup(html, "lxml")
    root = soup.find(id="docContent") or soup.find(id="pgContentWrap")
    if root is None:
        raise ValueError("page has no docContent block")
    for bad in root.select(".navheader, .navfooter, .docs-version, .feedback, script, style, .toc"):
        bad.decompose()
    out = []
    _block(root, out)
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"
    h1 = re.search(r"^#{1,2} (.+)$", text, re.M)
    return (h1.group(1) if h1 else "untitled"), text
