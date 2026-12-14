import math
import unittest

import pandas as pd

from src.text import classify_ticket, clean_text, preprocess, tfidf_manual


class TextTests(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(clean_text("Late!! order #ORD000123 @support #bad https://ex.com/2"), ["late"])
        self.assertEqual(preprocess("The delivery"), ["deliveri"])
        for text in pd.read_csv("data/raw/tickets.csv").ticket_text:
            words = clean_text(text)
            self.assertTrue(all(w.isalpha() and w.islower() for w in words))
            self.assertFalse(set(words) & {"ord", "https", "support", "worstservice", "example"})

    def test_manual(self):
        docs = ["refund refund late", "late"]
        self.assertAlmostEqual(tfidf_manual(docs, 0, "refund"), 2 / 3 * math.log(2))
        self.assertEqual(tfidf_manual(docs, 1, "refund"), 0)

    def test_route(self):
        category, confidence = classify_ticket("my order has not arrived and it is late")
        self.assertEqual(category, "late_delivery")
        self.assertTrue(0 <= confidence <= 1)
        with self.assertRaises(ValueError):
            classify_ticket("  ")
