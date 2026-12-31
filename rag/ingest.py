"""Load documents from disk and split them into overlapping chunks.

Supported out of the box: .txt and .md files.
PDFs work if the optional `pypdf` package is installed
(`pip install pypdf`); without it, PDFs are skipped with a clear message.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

SUPPORTED = {".txt", ".md", ".pdf"}


@dataclass
class Chunk:
    id: str
    source: str        # file name the chunk came from
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        raise RuntimeError(
            f"skipping {path.name}: PDF support needs the optional "
            f"'pypdf' package (pip install pypdf)")
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def load_documents(folder: str | Path) -> list[tuple[str, str]]:
    """Return [(source_name, full_text), ...] for every supported file."""
    folder = Path(folder)
    if folder.is_file():
        files = [folder]
    else:
        files = sorted(p for p in folder.rglob("*")
                       if p.suffix.lower() in SUPPORTED)
    if not files:
        raise ValueError(f"no .txt/.md/.pdf documents found in {folder}")

    docs = []
    for path in files:
        try:
            text = (read_pdf(path) if path.suffix.lower() == ".pdf"
                    else path.read_text(encoding="utf-8", errors="ignore"))
        except RuntimeError as exc:
            print(f"warning: {exc}")
            continue
        if text.strip():
            docs.append((path.name, text))
    if not docs:
        raise ValueError(f"no readable text found in {folder}")
    return docs


def chunk_text(source: str, text: str, chunk_size: int = 600,
               overlap: int = 120) -> list[Chunk]:
    """Split on paragraph/sentence boundaries into ~chunk_size-char chunks
    with a small overlap so context is not lost at the edges."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive number of characters")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be at least 0 and smaller than "
                         "chunk_size")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    for para in paragraphs:
        if len(para) <= chunk_size:
            pieces.append(para)
        else:  # long paragraph -> split into sentences
            pieces.extend(s.strip() for s in
                          re.split(r"(?<=[.!?])\s+", para) if s.strip())

    chunks: list[Chunk] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) + 1 > chunk_size:
            chunks.append(Chunk(f"{source}#{len(chunks)}", source, current))
            current = current[-overlap:] + " " + piece if overlap else piece
        else:
            current = f"{current} {piece}".strip()
    if current:
        chunks.append(Chunk(f"{source}#{len(chunks)}", source, current))
    return chunks


def build_chunks(folder: str | Path, chunk_size: int = 600,
                 overlap: int = 120) -> list[Chunk]:
    chunks: list[Chunk] = []
    for source, text in load_documents(folder):
        chunks.extend(chunk_text(source, text, chunk_size, overlap))
    return chunks
