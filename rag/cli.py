"""Command-line interface.

Examples:
    python -m rag.cli ask "What is RAG?"                 # sample docs
    python -m rag.cli ask "What is RAG?" --docs my_docs  # your folder
    python -m rag.cli index --docs my_docs --save index.json
    python -m rag.cli ask "What is RAG?" --index index.json
    python -m rag.cli chat                               # interactive
"""

from __future__ import annotations

import argparse
import sys

from .answer import answer
from .index import TfidfIndex, build_index
from .ingest import build_chunks
from .web import tavily_search

DEFAULT_DOCS = "data/sample_docs"


def _load_index(args) -> object:
    if getattr(args, "index", None):
        return TfidfIndex.load(args.index)
    chunks = build_chunks(args.docs, chunk_size=args.chunk_size,
                          overlap=args.overlap)
    return build_index(chunks, embedder=args.embedder)


def _ask(index, question: str, top_k: int, mode: str,
         use_web: bool = False, min_score: float = 0.0) -> None:
    hits = index.search(question, top_k=top_k, min_score=min_score)
    if use_web:
        try:
            # Local documents stay first; live results extend the same
            # citation list instead of replacing the user's own sources.
            hits = hits + tavily_search(question, max_results=top_k)
        except Exception as exc:  # missing key/network: keep local answer
            print(f"warning: {exc}", file=sys.stderr)
    text, mode_used = answer(question, hits, mode=mode)
    print(f"\nAnswer ({mode_used}):\n{text}")
    if hits:
        print("\nSources:")
        for i, (chunk, score) in enumerate(hits, 1):
            preview = chunk.text.replace("\n", " ")[:110]
            print(f"  [{i}] {chunk.source} (score {score}) — {preview}...")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rag-chatbot",
        description="Ask questions over your own documents (RAG). "
                    "Works offline; add an API key for LLM answers.")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--docs", default=DEFAULT_DOCS,
                       help=f"folder/file with .txt/.md/.pdf docs "
                            f"(default: {DEFAULT_DOCS})")
        p.add_argument("--embedder", choices=["tfidf", "sentence-transformers"],
                       default="tfidf",
                       help="tfidf = offline default; sentence-transformers "
                            "= optional local neural embeddings")
        p.add_argument("--top-k", type=int, default=3)
        p.add_argument("--min-score", type=float, default=0.0,
                       help="drop chunks scoring below this (0 to 1); "
                            "try 0.05 to ignore weak matches")
        p.add_argument("--mode", choices=["auto", "extractive", "gemini",
                                          "openai"], default="auto")
        p.add_argument("--web", action="store_true",
                       help="also search the live web with Tavily "
                            "(needs TAVILY_API_KEY)")
        p.add_argument("--chunk-size", type=int, default=600,
                       help="characters per chunk when reading docs "
                            "(default: 600; smaller = more focused "
                            "chunks, larger = more context per chunk)")
        p.add_argument("--overlap", type=int, default=120,
                       help="characters shared between neighbouring "
                            "chunks (default: 120; must be smaller "
                            "than --chunk-size)")

    p_ask = sub.add_parser("ask", help="ask one question")
    p_ask.add_argument("question")
    p_ask.add_argument("--index", help="load a saved index.json instead "
                                       "of re-reading docs")
    common(p_ask)

    p_chat = sub.add_parser("chat", help="interactive chat loop")
    p_chat.add_argument("--index")
    common(p_chat)

    p_index = sub.add_parser("index", help="build and save an index")
    p_index.add_argument("--docs", default=DEFAULT_DOCS)
    p_index.add_argument("--save", default="index.json")
    p_index.add_argument("--chunk-size", type=int, default=600,
                         help="characters per chunk (default: 600)")
    p_index.add_argument("--overlap", type=int, default=120,
                         help="characters shared between neighbouring "
                              "chunks (default: 120)")

    args = parser.parse_args(argv)
    try:
        if args.command == "index":
            chunks = build_chunks(args.docs, chunk_size=args.chunk_size,
                                  overlap=args.overlap)
            TfidfIndex(chunks).save(args.save)
            print(f"Indexed {len(chunks)} chunks from {args.docs} "
                  f"-> {args.save}")
            return 0

        index = _load_index(args)
        if args.command == "ask":
            _ask(index, args.question, args.top_k, args.mode, args.web,
                 args.min_score)
        else:  # chat
            print("RAG chat — type a question, or 'quit' to exit.")
            while True:
                try:
                    question = input("\nYou: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if question.lower() in ("quit", "exit", ""):
                    break
                _ask(index, question, args.top_k, args.mode, args.web,
                     args.min_score)
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
