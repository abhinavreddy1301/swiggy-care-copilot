"""Ticket normalization and inference."""
import math
import os
import re
from functools import lru_cache
from pathlib import Path

import joblib
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

MODELS = Path(__file__).resolve().parents[1] / "models"
STEM = PorterStemmer()


def clean_text(s):
    s = re.sub(r"(?:https?://|www\.)\S+", " ", s.lower())
    s = re.sub(r"\b(?:order\s*)?#?ord\d+\b|[@#]\w+", " ", s)
    return re.findall(r"[a-z]+", s)


def preprocess(s):
    return [STEM.stem(w) for w in clean_text(s) if w not in ENGLISH_STOP_WORDS]


def tfidf_manual(corpus, doc_index, term):
    docs = [d.split() if isinstance(d, str) else d for d in corpus]
    doc = docs[doc_index]
    if term not in doc:
        return 0.0
    df = sum(term in d for d in docs)
    return doc.count(term) / len(doc) * math.log(len(docs) / df)


@lru_cache(maxsize=1)
def _encoder():
    from transformers import AutoModel, AutoTokenizer
    local = MODELS.parent / ".cache/minilm"
    source = os.getenv("MINILM_PATH") or (local if local.exists() else "sentence-transformers/all-MiniLM-L6-v2")
    return AutoTokenizer.from_pretrained(source), AutoModel.from_pretrained(source).eval()


def embed(texts):
    """MiniLM sentence embeddings with masked mean pooling and normalization."""
    import torch
    tokenizer, model = _encoder()
    batches = []
    with torch.inference_mode():
        for start in range(0, len(texts), 32):
            inputs = tokenizer(texts[start:start+32], padding=True, truncation=True,
                               max_length=256, return_tensors="pt")
            tokens = model(**inputs).last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1)
            pooled = (tokens * mask).sum(1) / mask.sum(1)
            batches.append(torch.nn.functional.normalize(pooled).numpy())
    import numpy as np
    values = np.concatenate(batches)
    assert values.shape == (len(texts), 384)
    return values


def network():
    from torch import nn
    return nn.Sequential(nn.Linear(384, 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 6))


@lru_cache(maxsize=1)
def _router():
    import json
    config = json.loads((MODELS / "router.json").read_text())
    if config["selected"] == "TF-IDF":
        return config, joblib.load(MODELS / "ticket_tfidf_v1.pkl")
    import torch
    model = network()
    model.load_state_dict(torch.load(MODELS / "ticket_mlp_v1.pt", weights_only=True))
    return config, model.eval()


def classify_ticket(text):
    if not isinstance(text, str) or not clean_text(text):
        raise ValueError("Ticket needs readable text")
    config, model = _router()
    if config["selected"] == "TF-IDF":
        probs = model.predict_proba([text])[0]
    else:
        import torch
        with torch.inference_mode():
            vector = torch.from_numpy(embed([" ".join(clean_text(text))]))
            probs = model(vector).softmax(1)[0].numpy()
    idx = int(probs.argmax())
    return config["labels"][idx], float(probs[idx])
