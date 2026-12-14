"""Session-local history with a bounded prompt view."""
import re
from threading import Lock

from .rag import cosine_sim
from .text import embed

MAX_CONTEXT_TOKENS = 150


class Memory:
    def __init__(self):
        self.buffer = []
        self.facts = {}
        self.vectors = []
        self.lock = Lock()

    def history_for_prompt(self):
        used = 0
        view = []
        for item in reversed(self.buffer):
            used += len(item["text"].split())
            if used > MAX_CONTEXT_TOKENS:
                break
            view.append(item)
        return view[::-1]

    def recall(self, query, k=2):
        if not self.vectors:
            return []
        v = embed([query])[0]
        hits = [dict(turn=i, text=t, score=cosine_sim(vec, v)) for i, t, vec in self.vectors]
        return sorted(hits, key=lambda h: -h["score"])[:k]

    def record(self, text, reply, order_id=None):
        for field, prefix in [("name", r"i am|my name is"), ("city", "from")]:
            match = re.search(rf"\b(?:{prefix})\s+([a-z]+)\b", text, re.I)
            if match and match[1].lower() not in {"my", "the", "a", "still", "waiting", "not"}:
                self.facts[field] = match[1].title()
        if order_id:
            self.facts["order_id"] = order_id
        self.vectors.append((len(self.vectors)+1, text, embed([text])[0]))
        self.buffer.extend([dict(role="user", text=text), dict(role="AI", text=reply)])
