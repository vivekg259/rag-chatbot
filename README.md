# RAG Chatbot

Ask questions over your own documents — a complete Retrieval-Augmented
Generation pipeline in pure Python.

**Runs fully offline by default:** TF-IDF retrieval + extractive answers
with citations, no API key, no packages to install, no cost. Add a
Gemini or OpenAI key and the same retrieved chunks are sent to the model
for generated, citation-backed answers. With `--web`, live Tavily search
results join the local chunks in the same citation list. Optional
upgrades: local neural embeddings (`sentence-transformers`), PDF
ingestion (`pypdf`) and a FastAPI HTTP endpoint.

Built by **Vivek Gupta** (Generative AI / LLM evaluation).

## Architecture

```text
                 ┌─────────────────────── INGESTION ───────────────────────┐
  .txt/.md/.pdf ─► load documents ─► split into overlapping chunks ─► embed
                                                                          │
                                          TF-IDF vectors (default, offline)
                                          or sentence-transformers (optional)
                                                                          │
                                                                    ┌─────▼─────┐
                                                                    │   INDEX   │
                                                                    └─────┬─────┘
                 ┌──────────────────────── QUERY ────────────────────────┤
  question ─────► embed question ─► cosine similarity ─► top-k chunks     │
                                                                          │
                                          ┌───────────────────────────────┘
                                          ▼
                          answer generation
                          ├─ extractive (default): best-matching sentences
                          │  from the chunks, with [1] [2] citations
                          └─ LLM (optional): Gemini/OpenAI answers ONLY
                             from the retrieved context, with citations
```

| File | Purpose |
|---|---|
| `rag/ingest.py` | Load `.txt`/`.md` (and `.pdf` via optional `pypdf`); chunk with overlap |
| `rag/index.py` | TF-IDF index (stdlib only) + optional sentence-transformers index |
| `rag/answer.py` | Extractive answers; optional Gemini/OpenAI grounded generation |
| `rag/web.py` | Optional Tavily live web search, converted to cited chunks |
| `rag/cli.py` | `ask`, `chat` and `index` commands |
| `api.py` | Optional FastAPI endpoint (`POST /ask`) |
| `data/sample_docs/` | 3 sample documents (RAG, LLM evaluation, prompt engineering) |
| `tests/test_rag.py` | Unit tests |

## Setup

Requires Python 3.10+. No dependencies for the default mode.

```bash
git clone <your-repo-url>
cd rag-chatbot
```

Optional extras (install only what you need):

```bash
pip install pypdf                  # PDF documents
pip install sentence-transformers  # local neural embeddings
pip install fastapi uvicorn        # HTTP API
```

## Usage

```bash
# Ask a question over the included sample docs (offline demo)
python -m rag.cli ask "Why does RAG reduce hallucination?"

# Ask over your own documents
python -m rag.cli ask "What is the leave policy?" --docs path/to/my_docs

# Interactive chat
python -m rag.cli chat --docs path/to/my_docs

# Ignore weak matches (chunks scoring below 0.05 are dropped, so an
# off-topic question gets an honest "I don't know" instead of a
# citation to an irrelevant chunk)
python -m rag.cli ask "What is the leave policy?" --min-score 0.05

# Tune chunking: smaller chunks are more focused, larger chunks carry
# more context; overlap keeps sentences at chunk edges from losing meaning
python -m rag.cli ask "What is the leave policy?" --chunk-size 300 --overlap 60

# Build a reusable index once, then query it
python -m rag.cli index --docs path/to/my_docs --save index.json
python -m rag.cli ask "What is the leave policy?" --index index.json

# Add live web results to your local documents (key from environment)
export TAVILY_API_KEY=<your-key>
python -m rag.cli ask "What changed in RAG this month?" --web

# Generated answers instead of extractive ones (key from environment)
export GEMINI_API_KEY="your-key"   # or OPENAI_API_KEY
python -m rag.cli ask "Why does RAG reduce hallucination?" --mode auto

# Neural embeddings instead of TF-IDF (local model, still no API key)
python -m rag.cli ask "Why does RAG reduce hallucination?" --embedder sentence-transformers
```

## Example output

```text
$ python -m rag.cli ask "Why does RAG reduce hallucination?"

Answer (extractive):
RAG reduces hallucination because the model can point to real source text
instead of inventing facts. [1] This makes RAG popular for chatbots over
company policies, product manuals, support tickets and study material. [1]
A hallucination is a confident statement that is not supported by evidence. [2]

Sources:
  [1] what-is-rag.txt (score 0.2251) — ...Those passages are then placed into
      the prompt as context, and the model is instructed to answer using that...
  [2] llm-evaluation.txt (score 0.1579) — ...such as length, format and tone;
      and safety, meaning whether the response contains harmful, biased or...
  [3] what-is-rag.txt (score 0.1283) — What is Retrieval-Augmented Generation
      (RAG)? Retrieval-Augmented Generation, usually shortened to RAG, is a...
```

If nothing relevant is retrieved — or every chunk scores below
`--min-score` — the chatbot says it doesn't know instead
of inventing an answer — the same behaviour the LLM prompt enforces in
generated mode.

## HTTP API (optional)

```bash
pip install fastapi uvicorn
uvicorn api:app --reload
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?", "web": true}'
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## Design notes & limitations

- **Why TF-IDF by default?** It needs no downloads or keys, is fully
  explainable (shared rare words drive the score), and is a solid baseline.
  Its weakness is vocabulary mismatch — a question using synonyms may miss
  the right chunk. The `--embedder sentence-transformers` option fixes
  that with local neural embeddings while staying key-free.
- **Extractive answers can't hallucinate** — every sentence is copied from
  your documents with a citation. LLM mode is more fluent, so its prompt
  restricts the model to the retrieved context and demands citations; any
  API failure falls back to extractive mode instead of crashing.
- **Keys live in the environment only**, never in code. If Tavily is
  unavailable or its key is missing, `--web` warns and the local-document
  answer still works.
- Natural next steps: a vector database (Chroma/FAISS) for large corpora,
  hybrid keyword+vector search, re-ranking, and answer evaluation with
  the companion [LLM Eval Tool](../llm-eval-tool).

## License

MIT
