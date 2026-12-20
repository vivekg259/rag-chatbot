"""Tests — run with:  python -m unittest discover -s tests -v"""

import tempfile
import unittest
from pathlib import Path

from rag.answer import extractive_answer
from rag.index import TfidfIndex
from rag.ingest import build_chunks, chunk_text


class TestChunking(unittest.TestCase):
    def test_chunks_have_source_and_text(self):
        chunks = chunk_text("doc.txt", "Para one is here.\n\nPara two follows.")
        self.assertTrue(chunks)
        self.assertEqual(chunks[0].source, "doc.txt")


class TestRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = TfidfIndex(build_chunks("data/sample_docs"))

    def test_finds_rag_document(self):
        hits = self.index.search("How does RAG reduce hallucination?")
        self.assertTrue(hits)
        self.assertEqual(hits[0][0].source, "what-is-rag.txt")

    def test_finds_evaluation_document(self):
        hits = self.index.search("What is LLM-as-judge evaluation?")
        self.assertTrue(hits)
        self.assertEqual(hits[0][0].source, "llm-evaluation.txt")

    def test_unknown_topic_returns_nothing(self):
        hits = self.index.search("quantum chromodynamics lattice gauge")
        self.assertEqual(hits, [])

    def test_save_and_load_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "index.json"
            self.index.save(path)
            loaded = TfidfIndex.load(path)
            self.assertEqual(len(loaded.chunks), len(self.index.chunks))


class TestAnswer(unittest.TestCase):
    def test_extractive_answer_cites_source(self):
        index = TfidfIndex(build_chunks("data/sample_docs"))
        hits = index.search("Why does RAG reduce hallucination?")
        text = extractive_answer("Why does RAG reduce hallucination?", hits)
        self.assertIn("[1]", text)

    def test_no_hits_says_dont_know(self):
        self.assertIn("don't know", extractive_answer("anything", []))


if __name__ == "__main__":
    unittest.main()
