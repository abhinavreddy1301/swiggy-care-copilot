"""Run the scripted conversation and independent order checks."""
import pandas as pd

from .agent import run_agent
from .memory import Memory
from .prepare import table
from .rag import ROOT

CASES = [
    ("ORD000266 was delivered so late, what do I get?", 104, 100),
    ("Order ORD000047 arrived late", 58, 50),
    ("ORD000009 reached after a long wait", 30, 50),
    ("ORD000001 was a bit late", 29, 0),
    ("ORD000002 was fine, just checking the status", 8, 0),
    ("ORD999999 never reached me", None, None),
    ("Where is ORD00026?", None, None),
    ("How long does a card refund take?", None, None),
    ("   ", None, None),
]


def actions(r):
    return [t["action"] for t in r["trace"]]


def report():
    session = Memory()
    log = []
    for i, msg in enumerate((ROOT / "docs/session.txt").read_text().splitlines(), 1):
        r = run_agent(msg, session)
        recall = ", ".join(f"turn {h['turn']} ({h['score']:.5f})" for h in r["recalled"])
        log.append(f"### Turn {i}\n\nUser — {msg}\n\nCopilot — {r['answer']}\n\n"
                   f"Tools — {', '.join(actions(r)) or 'none'}. History at input — {r['tokens']} words. "
                   f"Dropped — {r['dropped']}. Recall — {recall or 'none'}.")
    rows = []
    for i, (msg, delay, amount) in enumerate(CASES, 1):
        r = run_agent(msg, Memory())
        calls = actions(r)
        reply = r["answer"]
        if delay is not None:
            ok = f"{delay} minutes" in reply and f"INR {amount}." in reply and "[P01]" in reply
        elif i == 6:
            ok = calls == ["get_order_details"] and "error" in r["trace"][0]["observation"]
        elif i == 8:
            ok = calls == ["search_policy"] and "[P02]" in reply
        else:
            ok = not calls and "Please" in reply
        rows.append([msg.strip() or "(whitespace)", ", ".join(calls) or "none", reply, ok])
    scenarios = pd.DataFrame(rows, columns=["message", "tools", "answer", "match"])
    body = (ROOT / "docs/agent_rules.md").read_text()
    path = ROOT / "docs/agent_report.md"
    path.write_text(body + "\n\n## Session\n\n" + "\n\n".join(log) +
                    "\n\n## Fresh sessions\n\n" + table(scenarios.set_index("message")) + "\n")
    assert scenarios.match.all()


if __name__ == "__main__":
    report()
