"""Deterministic first-source quotation."""
import json

from .rag import ROOT, retrieve

MIN_SCORE = .20
REFUSAL = "No policy found for this question."
TEMPLATE = (ROOT / "prompts/system_prompt.md").read_text()


def build_prompt(query, chunks, history):
    context = "\n".join(f"[{c['id']}] {json.dumps(c['text'], ensure_ascii=False)}" for c in chunks)
    return TEMPLATE.format(context=context or "INSUFFICIENT", history=json.dumps(history),
                           query=json.dumps(query))


def mock_llm(prompt):
    first = prompt.split("\nContext\n", 1)[1].splitlines()[0]
    if first == "INSUFFICIENT":
        return REFUSAL
    tag, payload = first.split(" ", 1)
    text = json.loads(payload)
    if text.startswith("## "):
        text = text.partition("\n")[2]
    return " ".join(text.split()[:78]) + " " + tag


def answer(query):
    hits = retrieve(query)
    return mock_llm(build_prompt(query, hits if hits and hits[0]["score"] >= MIN_SCORE else [], []))
