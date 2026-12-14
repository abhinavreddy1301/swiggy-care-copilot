"""Rule-based care routing with an auditable tool trace."""
import json
import re

from . import tools
from .llm import MIN_SCORE, build_prompt, mock_llm
from .text import classify_ticket, clean_text

TOPICS = {"late_delivery": "delivery", "payment_failure": "payment",
          "wrong_or_missing_item": "item", "app_or_account": "account",
          "refund_status": "refund", "food_quality": "food"}


def run_agent(message, session):
    with session.lock:
        return _run(message, session)


def _run(message, session):
    trace = []
    ids = re.findall(r"\bORD(?!ER\b|ERS\b)[\w-]*", message, re.I)
    oid = ids[0] if ids else None
    category = classify_ticket(message)[0] if clean_text(message) else None
    perceived = dict(text=message, order_id=oid, category=category)
    history = session.history_for_prompt()
    recalls = session.recall(message)
    context = dict(facts=session.facts.copy(), history=history, recalls=recalls)
    result = dict(trace=trace, perceived=perceived, recalled=recalls,
                  tokens=sum(len(t["text"].split()) for t in history),
                  dropped=len(history) < len(session.buffer))

    def finish(reply, known=None):
        session.record(message, reply, known)
        return dict(result, answer=reply)

    def call(tool, reason, **args):
        obs = tool(**args)
        trace.append(dict(thought=reason, action=tool.__name__, action_input=args, observation=obs))
        return obs

    if not message.strip():
        return finish("Please enter a message so I can help.")
    if ids and (len(set(ids)) > 1 or not re.fullmatch(r"ORD[0-9]{6}", oid)):
        return finish("Please provide one order ID in the format ORD followed by six digits.")
    lower = message.lower()
    if not oid and re.search(r"\b(late|lateness|delay\w*|compensat\w*|long wait)\b", lower):
        oid = session.facts.get("order_id", None)
    chunks = []
    if oid:
        details = call(tools.get_order_details, "Verify the order before further checks.", order_id=oid)
        if "error" in details:
            return finish("Sorry, I couldn't find that order. Please check the ID.")
        credit = call(tools.check_delay_compensation, "Apply the P01 delay bands.", order_id=oid)
        call(tools.predict_refund_risk, "Flag orders for internal review.", order_id=oid)
        delay = credit["delay_min"]
        timing = f"{delay} minutes late" if delay >= 0 else f"{-delay} minutes early"
        chunks = [dict(id="P01", text=f"{oid} arrived {timing}. Delay credit is INR {credit['amount_inr']}.")]
    elif re.search(r"what did i ask|earlier about|previous question", lower):
        if recalls:
            hit = recalls[0]
            chunks = [dict(id="MEMORY", text=f"On turn {hit['turn']} you asked {hit['text']}")]
    elif re.search(r"remind me|my name\?|which order|where am i from", lower):
        facts = session.facts
        chunks = [dict(id="MEMORY", text=f"Name {facts.get('name', 'unknown')}, city "
                       f"{facts.get('city', 'unknown')}, order {facts.get('order_id', 'unknown')}.")]
    elif re.match(r"^(hi|hello)\b", lower) and "?" not in lower:
        return finish("Hello! How can I help with your order?")
    elif category in TOPICS:
        hits = call(tools.search_policy, f"Search handbook for the {TOPICS[category]} queue.",
                    query=message)["results"]
        if hits and hits[0]["score"] >= MIN_SCORE:
            chunks = hits
    if chunks:
        chunks.extend(dict(id="TOOL", text=json.dumps(t["observation"])) for t in trace)
    else:
        context["observations"] = trace
    return finish(mock_llm(build_prompt(message, chunks, context)), oid)
