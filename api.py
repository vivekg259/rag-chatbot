"""Optional FastAPI endpoint (pip install fastapi uvicorn).

Run:  uvicorn api:app --reload
Then: POST http://127.0.0.1:8000/ask  {"question": "What is RAG?"}
"""

try:
    from fastapi import FastAPI
    from pydantic import BaseModel
except ImportError as exc:  # keep the core project dependency-free
    raise SystemExit(
        "FastAPI is optional. Install it with: pip install fastapi uvicorn"
    ) from exc

from rag.answer import answer
from rag.index import build_index
from rag.ingest import build_chunks
from rag.web import tavily_search

app = FastAPI(title="RAG Chatbot")
_index = build_index(build_chunks("data/sample_docs"))


class AskRequest(BaseModel):
    question: str
    top_k: int = 3
    min_score: float = 0.0
    web: bool = False


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(_index.chunks)}


@app.post("/ask")
def ask(req: AskRequest):
    hits = _index.search(req.question, top_k=req.top_k,
                         min_score=req.min_score)
    web_error = None
    if req.web:
        try:
            hits = hits + tavily_search(req.question,
                                        max_results=req.top_k)
        except Exception as exc:  # keep the local answer available
            web_error = str(exc)
    text, mode_used = answer(req.question, hits, mode="auto")
    return {
        "answer": text,
        "mode": mode_used,
        "sources": [{"source": c.source, "score": s, "text": c.text}
                    for c, s in hits],
        "web_error": web_error,
    }
