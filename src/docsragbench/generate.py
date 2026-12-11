"""Answer generation with a local model (Ollama) and cheap, checkable answer metrics.

Order of trust: numeric match, citation validity, abstention, and only then a small-model judge that is itself checked against labels.
"""
import json
import re
import urllib.request

from .relevance import covered_spans

ABSTAIN = "NOT IN THE DOCUMENTS"
SYSTEM = f"""You answer questions about PostgreSQL using only the numbered context passages below.
Rules: answer briefly (one to three sentences). Cite the passage ids you used in square brackets, for example [sql-select#12].
If the passages do not contain the answer, reply exactly: {ABSTAIN}
Do not use knowledge from outside the passages."""


def build_messages(question, chunks):
    context = "\n\n".join(f"[{c.id}]\n{c.text}" for c in chunks)
    return [dict(role="system", content=SYSTEM), dict(role="user", content=f"Context passages:\n\n{context}\n\nQuestion: {question}")]


class OllamaClient:
    def __init__(self, model="qwen3:8b", host="http://127.0.0.1:11434", seed=0, timeout=600):
        self.model, self.host, self.seed, self.timeout = model, host, seed, timeout

    def chat(self, messages, num_predict=400):
        body = dict(model=self.model, messages=messages, stream=False, think=False,
                    options=dict(temperature=0, seed=self.seed, num_predict=num_predict, num_ctx=8192))
        req = urllib.request.Request(self.host + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["message"]["content"].strip()


class StubClient:
    """Deterministic stand-in for tests: answers with the first sentence of the first context passage."""
    model = "stub"

    def chat(self, messages, num_predict=400):
        user = messages[-1]["content"]
        m = re.search(r"\[([^\]]+)\]\n(.+)", user)
        return f"{m.group(2).split('. ')[0]}. [{m.group(1)}]" if m else ABSTAIN


# ---- checks ----
MULT = dict(thousand=1e3, million=1e6, billion=1e9)
NUM = re.compile(r"(\d[\d,]*\.?\d*)\s*(thousand|million|billion)?", re.I)
WORD_NUMS = dict(zero=0, one=1, two=2, three=3, four=4, five=5, six=6, seven=7, eight=8, nine=9, ten=10)


def numbers(text):
    """Numeric values mentioned in a text (digits, with thousand/million/billion, and small number words)."""
    vals = set()
    for m in NUM.finditer(text):
        try:
            v = float(m.group(1).replace(",", "").rstrip("."))
        except ValueError:
            continue
        vals.add(v * MULT.get((m.group(2) or "").lower(), 1))
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in WORD_NUMS:
            vals.add(float(WORD_NUMS[w]))
    return vals


def numeric_match(answer, gold_answer):
    """Every number in the gold answer appears in the answer. False when the gold answer has no number."""
    gold = numbers(gold_answer)
    return bool(gold) and gold <= numbers(answer)


def abstained(answer):
    a = answer.lower()
    return ABSTAIN.lower() in a or bool(re.search(r"\b(cannot|can't|could not|unable to) (find|answer)|not (stated|mentioned|specified|covered) in", a))


def cited_ids(answer):
    return re.findall(r"\[([^\[\]\s]+#\d+)\]", answer)


def check_answer(answer, question, retrieved):
    """Cheap checks for one answer. `retrieved` is the list of chunks shown to the model."""
    ids = {c.id for c in retrieved}
    cites = cited_ids(answer)
    out = dict(abstained=abstained(answer), n_citations=len(cites), citations_valid=all(c in ids for c in cites) and bool(cites))
    if question["type"] != "unanswerable":
        by_id = {c.id: c for c in retrieved}
        out["cites_gold"] = any(covered_spans(by_id[c], question["gold_spans"]) for c in cites if c in by_id)
        out["gold_in_context"] = any(covered_spans(c, question["gold_spans"]) for c in retrieved)
    if question["type"] == "numeric":
        out["numeric_match"] = numeric_match(answer, question["gold_answer"])
    return out


JUDGE_SYSTEM = """You grade an answer to a question about PostgreSQL. You are given the question, a reference answer and the candidate answer.
Reply with only a JSON object: {"correct": true or false}. "correct" is true when the candidate states the same facts as the reference answer
(wording may differ). It is false if it contradicts the reference, misses a key fact, or says the information is not available."""


def judge(client, question, gold_answer, answer):
    msg = [dict(role="system", content=JUDGE_SYSTEM),
           dict(role="user", content=f"Question: {question}\nReference answer: {gold_answer}\nCandidate answer: {answer}")]
    text = client.chat(msg, num_predict=40)
    m = re.search(r"\{.*?\}", text, re.S)
    try:
        return bool(json.loads(m.group(0))["correct"]) if m else None
    except (json.JSONDecodeError, KeyError):
        return None


def cohens_kappa(a, b):
    """Agreement between two lists of booleans, corrected for chance."""
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
