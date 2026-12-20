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

app = FastAPI(title="RAG Chatbot")
_index = build_index(build_chunks("data/sample_docs"))


class AskRequest(BaseModel):
    question: str
    top_k: int = 3


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(_index.chunks)}


@app.post("/ask")
def ask(req: AskRequest):
    hits = _index.search(req.question, top_k=req.top_k)
    text, mode_used = answer(req.question, hits, mode="auto")
    return {
        "answer": text,
        "mode": mode_used,
        "sources": [{"source": c.source, "score": s, "text": c.text}
                    for c, s in hits],
    }
