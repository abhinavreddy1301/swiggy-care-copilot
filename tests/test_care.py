import json
import unittest
from unittest.mock import patch

from src.agent import run_agent
from src.eval_agent import CASES, actions
from src.llm import REFUSAL, answer, build_prompt, mock_llm
from src.memory import Memory
from src.rag import STORE, ROOT, fixed_chunks, section_chunks, retrieve
from src.tools import check_delay_compensation, predict_refund_risk


class CareTest(unittest.TestCase):
    def test_index(self):
        raw = (ROOT / "data/raw/policies.md").read_text()
        self.assertEqual("".join(c["text"] for c in fixed_chunks(raw)), raw)
        sections = section_chunks(raw)
        self.assertEqual(len(sections), 12)
        for stored, source in zip(json.loads(STORE.read_text()), sections, strict=True):
            self.assertEqual(stored["text"], source["text"])
            self.assertEqual(len(stored["vector"]), 384)
        hits = retrieve("How long does a card refund take?")
        self.assertEqual(len(hits), 3)
        self.assertEqual(hits[0]["id"], "P02")
        self.assertEqual(hits, sorted(hits, key=lambda c: -c["score"]))
        prompt = build_prompt("question", hits, [])
        self.assertEqual(mock_llm(prompt), mock_llm(prompt))
        self.assertLess(len(mock_llm(prompt).split()), 80)
        self.assertTrue(mock_llm(prompt).endswith("[P02]"))

    def test_refusals(self):
        for row in (ROOT / "docs/queries.tsv").read_text().splitlines()[-3:]:
            self.assertEqual(answer(row.split("\t")[0]), REFUSAL)

    def test_ids(self):
        for oid in ["ORD00026", "ORD999999", None]:
            for fn in [check_delay_compensation, predict_refund_risk]:
                self.assertIn("error", fn(oid))
        for idx, expected in [(5, ["get_order_details"]), (6, []), (8, [])]:
            r = run_agent(CASES[idx][0], Memory())
            self.assertEqual(actions(r), expected)

    def test_credit(self):
        for msg, delay, amount in CASES[:5]:
            r = run_agent(msg, Memory())
            self.assertIn(f"{delay} minutes", r["answer"])
            self.assertIn(f"INR {amount}. [P01]", r["answer"])
            for t in r["trace"]:
                self.assertEqual(set(t), {"thought", "action", "action_input", "observation"})
        with patch("src.tools._lookup", return_value={"actual_delivery_min": 90, "promised_eta_min": 30}):
            self.assertEqual(check_delay_compensation("ORD000001")["amount_inr"], 100)

    def test_session(self):
        session = Memory()
        results = [run_agent(msg, session) for msg in (ROOT / "docs/session.txt").read_text().splitlines()]
        self.assertTrue(all(r["tokens"] <= 150 for r in results))
        self.assertEqual(len(session.buffer), 24)
        self.assertEqual(len(session.vectors), 12)
        self.assertIn("INR 100", results[2]["answer"])
        self.assertTrue(results[10]["dropped"])
        for fact in ["Aarav", "Pune", "ORD000266"]:
            self.assertIn(fact, results[10]["answer"])
        self.assertEqual(results[11]["recalled"][0]["turn"], 6)
        self.assertIn("registered mobile number", results[11]["answer"])
        self.assertNotIn("Aarav", run_agent("What is my name?", Memory())["answer"])
