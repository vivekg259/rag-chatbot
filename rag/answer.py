"""Answer generation.

Two modes:
1. Extractive (default, offline): pick the sentences from the retrieved
   chunks that best match the question and return them with citations.
   No API key, no cost, and every word comes straight from your documents.
2. LLM (optional): if GEMINI_API_KEY or OPENAI_API_KEY is set, send the
   retrieved chunks as context and ask the model to answer ONLY from them,
   citing sources like [1], [2]. This is the classic RAG pattern.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request

from .index import tokenize
from .ingest import Chunk

LLM_PROMPT = """Answer the question using ONLY the context below.
If the context does not contain the answer, say "I don't know based on the provided documents."
Cite the chunks you use like [1], [2].

CONTEXT:
{context}

QUESTION: {question}"""


def extractive_answer(question: str,
                      hits: list[tuple[Chunk, float]]) -> str:
    if not hits:
        return ("I don't know based on the provided documents. "
                "(No relevant chunk was retrieved.)")
    q_tokens = set(tokenize(question))
    scored_sentences: list[tuple[int, str, str]] = []
    for rank, (chunk, _score) in enumerate(hits, 1):
        for sentence in re.split(r"(?<=[.!?])\s+", chunk.text):
            sentence = sentence.strip()
            if len(sentence) < 20:
                continue
            overlap = len(q_tokens & set(tokenize(sentence)))
            if overlap:
                scored_sentences.append((overlap, sentence, f"[{rank}]"))
    if not scored_sentences:
        chunk = hits[0][0]
        return f"{chunk.text.strip()} [1]"
    scored_sentences.sort(key=lambda item: item[0], reverse=True)
    picked, seen = [], set()
    for _overlap, sentence, cite in scored_sentences:
        if sentence not in seen:
            picked.append(f"{sentence} {cite}")
            seen.add(sentence)
        if len(picked) == 3:
            break
    return " ".join(picked)


def _post_json(url: str, payload: dict, headers: dict) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode())


def llm_answer(question: str, hits: list[tuple[Chunk, float]],
               provider: str) -> str:
    context = "\n\n".join(
        f"[{i}] (source: {chunk.source}) {chunk.text}"
        for i, (chunk, _s) in enumerate(hits, 1))
    prompt = LLM_PROMPT.format(context=context, question=question)

    if provider == "gemini":
        key = os.environ["GEMINI_API_KEY"]
        model = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
        data = _post_json(
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={key}",
            {"contents": [{"parts": [{"text": prompt}]}]}, {})
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()

    key = os.environ["OPENAI_API_KEY"]
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    data = _post_json(
        "https://api.openai.com/v1/chat/completions",
        {"model": model, "temperature": 0,
         "messages": [{"role": "user", "content": prompt}]},
        {"Authorization": f"Bearer {key}"})
    return data["choices"][0]["message"]["content"].strip()


def answer(question: str, hits: list[tuple[Chunk, float]],
           mode: str = "auto") -> tuple[str, str]:
    """mode: 'auto' (LLM if a key exists, else extractive),
    'extractive', 'gemini', 'openai'. Returns (answer_text, mode_used)."""
    if mode == "auto":
        mode = ("gemini" if os.environ.get("GEMINI_API_KEY")
                else "openai" if os.environ.get("OPENAI_API_KEY")
                else "extractive")
    if mode in ("gemini", "openai"):
        env_key = "GEMINI_API_KEY" if mode == "gemini" else "OPENAI_API_KEY"
        if not os.environ.get(env_key):
            return (f"({env_key} not set — falling back to extractive)\n"
                    + extractive_answer(question, hits), "extractive")
        try:
            return llm_answer(question, hits, mode), mode
        except Exception as exc:  # network/quota — degrade gracefully
            return (f"(LLM call failed: {exc} — extractive fallback)\n"
                    + extractive_answer(question, hits), "extractive")
    return extractive_answer(question, hits), "extractive"
