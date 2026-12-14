"""Train both routers on identical stratified ticket indices."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from .prepare import table
from .text import MODELS, clean_text, embed, network, preprocess, tfidf_manual


def train():
    df = pd.read_csv("data/raw/tickets.csv")
    texts = df.ticket_text.tolist()
    labels, y = np.unique(df.category, return_inverse=True)
    tr, te = train_test_split(np.arange(len(y)), stratify=y, random_state=42, test_size=.2)
    tf = make_pipeline(TfidfVectorizer(analyzer=preprocess), LogisticRegression(random_state=42))
    tf.fit(df.ticket_text.iloc[tr], y[tr])
    joblib.dump(tf, MODELS / "ticket_tfidf_v1.pkl")
    preds = {"TF-IDF": tf.predict(df.ticket_text.iloc[te])}
    vectors = torch.from_numpy(embed([" ".join(clean_text(t)) for t in texts]))
    torch.manual_seed(42)
    model = network()
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    criterion = torch.nn.CrossEntropyLoss()
    losses = {}
    for epoch in range(1, 101):
        optimizer.zero_grad()
        logits = model(vectors[tr])
        loss = criterion(logits, torch.tensor(y[tr], dtype=torch.long))
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0:
            losses[epoch] = loss.item()
    torch.save(model.state_dict(), MODELS / "ticket_mlp_v1.pt")
    model.eval()
    with torch.no_grad():
        pred = model(vectors).argmax(1).numpy()
    preds["MiniLM"] = pred[te]
    scores = {}
    sections = []
    for name, values in preds.items():
        p, r, f, n = precision_recall_fscore_support(y[te], values, zero_division=0)
        scores[name] = np.append(f, f.mean())
        stats = pd.DataFrame(dict(precision=p, recall=r, F1=f, count=n), index=labels)
        matrix = pd.DataFrame(confusion_matrix(y[te], values), index=labels, columns=labels)
        sections.extend([f"## {name}", table(stats), "Rows are true categories and columns are predictions.", table(matrix)])
    best = max(scores, key=lambda k: scores[k][-1])
    (MODELS / "router.json").write_text(json.dumps(dict(labels=labels.tolist(), selected=best), indent=2))
    comparison = pd.DataFrame(scores, index=[*labels, "Macro-F1"])
    print(comparison)
    errors = []
    seen = set()
    for name in sorted(scores, key=lambda k: -scores[k][-1]):
        for i in np.flatnonzero(preds[name] != y[te]):
            row = df.iloc[te[i]]
            if row.ticket_text in seen:
                continue
            seen.add(row.ticket_text)
            errors.append([row.ticket_id, name, row.ticket_text, row.category, labels[preds[name][i]]])
    print(errors[:5], losses, np.mean(pred[tr]==y[tr]), np.mean(pred[te]==y[te]))
    return df, sections, comparison, losses, errors, best, np.mean(pred[tr]==y[tr]), np.mean(pred[te]==y[te])


def report(df, sections, comparison, losses, errors, best, train_acc, test_acc):
    texts = df.ticket_text.tolist()
    examples = pd.DataFrame({"original": texts[:5],
                             "clean": [" ".join(clean_text(t)) for t in texts[:5]]})
    matrices = []
    for name, vectorizer in [("Counts", CountVectorizer), ("TF-IDF", TfidfVectorizer)]:
        m = vectorizer(analyzer=preprocess).fit_transform(texts)
        matrices.append([name, m.shape, m.shape[1], 100 * (1 - m.nnz / np.prod(m.shape))])
    shapes = pd.DataFrame(matrices, columns=["matrix", "shape", "vocabulary", "zero %"]).set_index("matrix")
    docs = [preprocess(t) for t in texts]
    doc = docs[0]
    freq = sum("refund" in d for d in docs)
    ranked = sorted(((w, tfidf_manual(docs, 0, w)) for w in set(doc)), key=lambda a: (-a[1], a[0]))
    causes = {
        "T0646": "The longer refund clause outweighs cold and stale food.",
        "T0091": "A blank screen in the second complaint suggests an app fault.",
        "T0756": "Wallet and money dominate the address update problem.",
        "T0596": "Wrong item and forgotten side are specific packing cues.",
        "T0547": "Declined transaction and reduced balance suggest a failed payment.",
    }
    mistakes = pd.DataFrame(errors[:5], columns=["ID", "classifier", "text", "true", "predicted"])
    mistakes["likely cause"] = mistakes.ID.map(causes)
    if mistakes["likely cause"].isna().any():
        raise ValueError("Review explanations for changed errors")
    parts = ["# Ticket routing", "## Cleaning", table(examples),
             """Porter stemming merges variants without a dictionary, useful for short repeated
complaints. For example, delivery becomes deliveri, received becomes receiv and
promised becomes promis. Their word lemmas are delivery, receive and promise.
Only the sparse classifier removes English stop words and stems.""",
             "## Descriptive statistics on all tickets", table(df.category.value_counts().to_frame()),
             table(shapes), f"""For {df.ticket_id.iloc[0]} the processed terms are {' '.join(doc)}.
The refund score is ({doc.count('refund')} / {len(doc)}) × ln({len(docs)} / {freq})
= {tfidf_manual(docs, 0, 'refund'):.8f}. The five highest manual scores follow.
The classifier uses scikit-learn's smoothed and normalized TF-IDF fitted only on training tickets.""",
             table(pd.DataFrame(ranked[:5], columns=["term", "score"]).set_index("term")),
             "## Training", f"""Both classifiers share a stratified 720/180 split with seed 42.
Frozen all-MiniLM-L6-v2 encodes lightly cleaned text into 384 dimensions.
The full-batch network uses 64 hidden units, ReLU and 20% dropout to reduce
dependence on specific template cues. Adam uses a learning rate of 0.01 with
cross-entropy on raw logits. Evaluation disables dropout and gradients.

{table(pd.Series(losses, name="loss").rename_axis("epoch").to_frame())}

Loss fell from {losses[10]:.5f} at epoch 10 to {losses[100]:.5f} at epoch 100,
showing increasingly confident fits. Training accuracy of {train_acc:.2%}
versus {test_acc:.2%} on test suggests a small generalization gap, although
repeated templates can hide overfitting to synthetic language.""",
             *sections, "## F1 comparison", table(comparison),
             f"""Route with {best} for its higher macro-F1 across the six queues.
Using this test split to choose the router can overstate future performance.
All three neural errors had a second complaint. A follow-up asking which
issue to resolve first could help with these mixed tickets.""", table(mistakes.set_index("ID"))]
    Path("docs/text_report.md").write_text("\n\n".join(parts) + "\n", encoding="utf8")


if __name__ == "__main__":
    report(*train())
