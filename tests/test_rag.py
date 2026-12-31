"""Tests — run with:  python -m unittest discover -s tests -v"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rag.answer import extractive_answer
from rag.index import TfidfIndex
from rag.ingest import build_chunks, chunk_text
from rag.web import tavily_search


class TestChunking(unittest.TestCase):
    def test_chunks_have_source_and_text(self):
        chunks = chunk_text("doc.txt", "Para one is here.\n\nPara two follows.")
        self.assertTrue(chunks)
        self.assertEqual(chunks[0].source, "doc.txt")

    def test_smaller_chunk_size_makes_more_chunks(self):
        text = "\n\n".join(f"Paragraph number {i} has some words in it."
                           for i in range(10))
        big = chunk_text("doc.txt", text, chunk_size=600, overlap=50)
        small = chunk_text("doc.txt", text, chunk_size=80, overlap=10)
        self.assertGreater(len(small), len(big))

    def test_invalid_chunk_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            chunk_text("doc.txt", "Some text.", chunk_size=0)
        with self.assertRaises(ValueError):
            chunk_text("doc.txt", "Some text.", chunk_size=100, overlap=100)
        with self.assertRaises(ValueError):
            chunk_text("doc.txt", "Some text.", chunk_size=100, overlap=-1)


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

    def test_min_score_drops_weak_matches(self):
        question = "How does RAG reduce hallucination?"
        all_hits = self.index.search(question, top_k=10)
        strong = self.index.search(question, top_k=10, min_score=0.15)
        self.assertTrue(strong)
        self.assertLess(len(strong), len(all_hits))
        self.assertTrue(all(score >= 0.15 for _chunk, score in strong))

    def test_min_score_must_be_between_0_and_1(self):
        with self.assertRaises(ValueError):
            self.index.search("What is RAG?", min_score=1.5)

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


class TestWebSearch(unittest.TestCase):
    def test_missing_key_is_a_clear_error(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "TAVILY_API_KEY"):
                tavily_search("latest RAG news")

    def test_results_become_citation_ready_chunks(self):
        payload = {"results": [{
            "title": "Example update",
            "url": "https://example.com/update",
            "content": "A current result with enough detail to cite.",
            "score": 0.91,
        }]}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps(payload).encode()

        with patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}), \
                patch("rag.web.urllib.request.urlopen",
                      return_value=FakeResponse()) as urlopen:
            hits = tavily_search("latest RAG news", max_results=2)

        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][0].source,
                         "Example update (https://example.com/update)")
        self.assertEqual(hits[0][1], 0.91)
        request = urlopen.call_args.args[0]
        self.assertEqual(request.headers["Authorization"],
                         "Bearer test-key")
        self.assertEqual(json.loads(request.data)["max_results"], 2)


if __name__ == "__main__":
    unittest.main()
