"""Local handbook search with character offsets for overlap evaluation."""
import json
import re
from pathlib import Path

import numpy as np

from .text import embed

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "data/processed/policies.json"


def section_chunks(text):
    starts = list(re.finditer(r"^## (P\d{2}) ", text, re.M))
    return [dict(id=m[1], text=text[m.start():end].strip(), start=m.start(), end=end)
            for m, end in zip(starts, [m.start() for m in starts[1:]] + [len(text)])]


def fixed_chunks(text):
    return [dict(id=f"F{i//200+1:02}", text=text[i:i+200], start=i, end=min(i+200, len(text)))
            for i in range(0, len(text), 200)]


def cosine_sim(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.


def index_chunks(chunks):
    vectors = embed([c["text"] for c in chunks])
    assert vectors.shape == (len(chunks), 384)
    return [dict(c, vector=v.tolist()) for c, v in zip(chunks, vectors)]


def retrieve(query, k=3, store=STORE):
    if isinstance(store, (str, Path)):
        store = json.loads(Path(store).read_text())
    q = embed([query])[0].astype(float)
    hits = [dict(id=c["id"], text=c["text"], score=cosine_sim(q, c["vector"])) for c in store]
    return sorted(hits, key=lambda h: -h["score"])[:max(0, k)]
