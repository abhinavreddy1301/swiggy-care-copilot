"""Rebuild the two indexes and evaluate the three retrieval methods."""
import json
from itertools import combinations

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .prepare import table
from .rag import ROOT, STORE, cosine_sim, fixed_chunks, index_chunks, retrieve, section_chunks
from .text import clean_text


def words(s):
    return set(clean_text(s)) - ENGLISH_STOP_WORDS


def evaluate():
    raw = (ROOT / "data/raw/policies.md").read_text()
    sections, fixed = map(index_chunks, (section_chunks(raw), fixed_chunks(raw)))
    STORE.write_text(json.dumps(sections, indent=2))
    pairs = combinations([s["vector"] for s in sections], 2)
    diff = max(abs(cosine_sim(x, y) - cosine_similarity([x], [y])[0, 0]) for x, y in pairs)
    assert diff < 1e-6
    overlaps = {f["id"]: [s["id"] for s in sections if f["start"] < s["end"]
                           and f["end"] > s["start"]] for f in fixed}
    rows, ranks = [], []
    for line in (ROOT / "docs/queries.tsv").read_text().splitlines():
        q, gold = line.split("\t")
        sem = retrieve(q)
        char = retrieve(q, store=fixed)
        key = sorted(sections, key=lambda c: -len(words(q) & words(c["text"])))[:3]
        rows.append([q, gold, sem[0]["id"], char[0]["id"], key[0]["id"], sem[0]["score"]])
        if gold != "OUT":
            ranks.append([next((i for i, c in enumerate(hits, 1)
                                if gold in overlaps.get(c["id"], [c["id"]])), 4)
                          for hits in (sem, char, key)])
    results = pd.DataFrame(rows, columns=["query", "gold", "section", "fixed", "keyword", "score"])
    print(results.to_string(index=False), ranks)
    return results, pd.DataFrame(ranks, columns=["section", "fixed", "keyword"]), fixed, diff


def report():
    from .llm import answer, MIN_SCORE, REFUSAL
    results, ranks, fixed, diff = evaluate()
    responses = [answer(q) for q in results["query"]]
    results["citation"] = ["refused" if r == REFUSAL else r.split()[-1] for r in responses]
    inside, outside = responses[:12], responses[12:]
    correct = sum(r.endswith(f"[{g}]") for r, g in zip(inside, results.gold))
    hits = pd.DataFrame({f"hit@{k}": (ranks <= k).sum().map(lambda n: f"{n}/12 ({n/12:.2%})")
                         for k in (1, 3)})
    clips = "\n\n".join(f"**{c['id']}**\n\n    " + c["text"].replace("\n", "\n    ") for c in fixed[:3])
    text = f"""# Handbook retrieval

## Chunk boundaries

There are 12 policy sections and {len(fixed)} consecutive 200-character slices.
The first three slices below split conditions from amounts and payment methods
from timelines. A slice can contain parts of two policies.

{clips}

## Ranking

Both indexes use 384-dimensional MiniLM vectors. Maximum absolute cosine
difference from scikit-learn across all 66 section pairs was {diff:.3g}.
Fixed hits require any character overlap with the gold section. Keyword search
counts distinct shared non-stop words. Ties preserve handbook order.

{table(hits)}

{table(results.set_index('query'))}

Scores and citations use section search. The first twelve rows determine hit rates.
For question 1, food and hour resemble the food complaint deadline in both semantic
indexes. For question 12, the indirect request to talk to someone lacks an explicit
escalation cue. Fixed search also loses the Gold benefit in question 11 because
delivery and orders match the cash policy fragment.

Keyword misses recovered by section embeddings include bank money back versus
refunds (2), forgotten raita versus missing item (3), debited versus deducted (5),
rupees versus INR and an order-word tie (6), and coupons versus promo codes (8).
Fixed search additionally links unresolved tickets to an unsolved issue (12).

## Refusal check

The highest unrelated score was {results.score.iloc[12:].max():.5f} and the lowest
in-scope score was {results.score.iloc[:12].min():.5f}. MIN_SCORE = {MIN_SCORE}
falls between them. Correct citations numbered {correct}/12, with {inside.count(REFUSAL)}
false refusals and {outside.count(REFUSAL)}/3 exact unrelated refusals.
This small calibration set doubles as the evaluation set. Similarity alone cannot
guarantee a correct answer.

## Updating the handbook

Retrieval keeps the operative rule in one editable source.  
If 30 or 60 minutes changes, update the handbook and rebuild the index.  
Update the compensation tool and boundary tests at the same time.  
A citation lets staff check the exact wording behind a decision.  
Fine-tuning can leave old limits in the weights and needs fresh examples.  
Refund risk instead depends on patterns across many historical orders.  
A trained classifier estimates those probabilities from labeled outcomes.
"""
    (ROOT / "docs/rag_report.md").write_text(text)


if __name__ == "__main__":
    report()
