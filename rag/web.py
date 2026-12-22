"""Optional live web search through Tavily.

The local document pipeline stays dependency-free and offline by default.
When ``--web`` is used, Tavily results are converted into the same Chunk
shape as local documents, so answer generation and citations work the same
way for both sources. The API key is read only from TAVILY_API_KEY.
"""

from __future__ import annotations

import json
import os
import urllib.request

from .ingest import Chunk

TAVILY_SEARCH_URL = "https://api.tavily.com/search"


def tavily_search(question: str,
                  max_results: int = 3) -> list[tuple[Chunk, float]]:
    """Return Tavily results as citation-ready (Chunk, score) pairs."""
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError(
            "TAVILY_API_KEY is not set; web search was skipped")

    payload = {
        "query": question[:400],
        "max_results": max(1, min(max_results, 20)),
        "search_depth": "basic",
        "include_answer": False,
        "include_raw_content": False,
    }
    request = urllib.request.Request(
        TAVILY_SEARCH_URL,
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.loads(response.read().decode())

    hits: list[tuple[Chunk, float]] = []
    for position, result in enumerate(data.get("results", []), 1):
        content = str(result.get("content") or "").strip()
        url = str(result.get("url") or "").strip()
        if not content or not url:
            continue
        title = str(result.get("title") or url).strip()
        try:
            score = float(result.get("score") or 0)
        except (TypeError, ValueError):
            score = 0.0
        hits.append((
            Chunk(
                id=f"web#{position}",
                source=f"{title} ({url})",
                text=content,
            ),
            round(score, 4),
        ))
    return hits
