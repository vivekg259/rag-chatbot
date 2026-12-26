"""Retrieval index.

Default: TF-IDF + cosine similarity, implemented with the standard library
only — no downloads, no API key, works offline. TF-IDF matches on shared
words, which is simple and explainable.

Optional upgrade: if `sentence-transformers` is installed and you pass
--embedder sentence-transformers, chunks are embedded with a local neural
model instead, which also matches on meaning (synonyms, paraphrases).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from .ingest import Chunk

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on",
    "for", "and", "or", "it", "this", "that", "with", "as", "at", "by",
    "what", "how", "why", "when", "which", "who", "do", "does", "can",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower())
            if t not in STOPWORDS and len(t) > 1]


class TfidfIndex:
    """Classic TF-IDF vectors + cosine similarity."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        doc_tokens = [tokenize(c.text) for c in chunks]
        n = len(chunks)
        df = Counter()
        for tokens in doc_tokens:
            df.update(set(tokens))
        # idf: rare words count more than common words
        self.idf = {w: math.log((n + 1) / (count + 1)) + 1
                    for w, count in df.items()}
        self.vectors = [self._vectorize(tokens) for tokens in doc_tokens]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        tf = Counter(tokens)
        vec = {w: (1 + math.log(c)) * self.idf.get(w, 1.0)
               for w, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {w: v / norm for w, v in vec.items()}

    def search(self, query: str, top_k: int = 3,
               min_score: float = 0.0) -> list[tuple[Chunk, float]]:
        """Return top chunks scoring at least min_score (0 to 1).

        A small threshold (e.g. 0.05) drops weak matches that share only
        a common word with the question, so the chatbot can honestly
        say it doesn't know instead of citing an irrelevant chunk.
        """
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between 0 and 1")
        q_vec = self._vectorize(tokenize(query))
        scored = []
        for chunk, vec in zip(self.chunks, self.vectors):
            score = sum(q_vec[w] * vec.get(w, 0.0) for w in q_vec)
            if score > 0 and score >= min_score:
                scored.append((chunk, round(score, 4)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    # -- persistence: save chunks, rebuild vectors on load (fast for demos)
    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(
            {"chunks": [c.to_dict() for c in self.chunks]}, indent=2),
            encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "TfidfIndex":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([Chunk(**c) for c in data["chunks"]])


class SentenceTransformerIndex:
    """Optional neural embeddings (pip install sentence-transformers)."""

    def __init__(self, chunks: list[Chunk],
                 model_name: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise RuntimeError(
                "sentence-transformers is not installed; run "
                "`pip install sentence-transformers` or use the default "
                "TF-IDF embedder")
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        self.embeddings = self.model.encode(
            [c.text for c in chunks], normalize_embeddings=True)

    def search(self, query: str, top_k: int = 3,
               min_score: float = 0.0) -> list[tuple[Chunk, float]]:
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between 0 and 1")
        q = self.model.encode([query], normalize_embeddings=True)[0]
        scored = [(chunk, round(float(q @ emb), 4))
                  for chunk, emb in zip(self.chunks, self.embeddings)]
        scored = [s for s in scored if s[1] > 0 and s[1] >= min_score]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


def build_index(chunks: list[Chunk], embedder: str = "tfidf"):
    if embedder == "sentence-transformers":
        return SentenceTransformerIndex(chunks)
    return TfidfIndex(chunks)
