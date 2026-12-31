"""Tests: retrieval, citations, FR/EN answers, honest unknown.

Run: python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chatbot import DocumentChatbot  # noqa: E402
from src.documents import chunk_text  # noqa: E402

DOCS = Path(__file__).resolve().parent.parent / "sample_docs"


class TestChatbot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bot = DocumentChatbot(DOCS)

    def test_french_delivery_question_cites_source(self):
        answer = self.bot.answer("Quel est le délai de livraison ?")
        self.assertIn("jours ouvrables", answer.text)
        self.assertTrue(any("livraison" in c for c in answer.citations))

    def test_english_returns_question(self):
        answer = self.bot.answer("How many days do I have to return an item?")
        self.assertIn("14 days", answer.text)
        self.assertTrue(any("returns" in c for c in answer.citations))

    def test_unknown_question_is_honest(self):
        answer = self.bot.answer("Quelle est la météo demain à Agadir ?")
        self.assertIn("Je ne sais pas", answer.text)
        self.assertEqual(answer.citations, [])

    def test_chunking_respects_limit(self):
        chunks = chunk_text("Mot. " * 500, max_chars=200)
        self.assertTrue(all(len(c) <= 200 for c in chunks))
        self.assertGreater(len(chunks), 1)


if __name__ == "__main__":
    unittest.main()
