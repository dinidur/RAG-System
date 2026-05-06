"""
Ingest a PDF: extract text, chunk it, embed with sentence-transformers, save FAISS index.
Usage: python ingest.py <path/to/chemistry.pdf>
"""

import sys
import json
import pickle
from pathlib import Path

import fitz  # pymupdf
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rich.console import Console
from rich.progress import track

console = Console()

CHUNK_SIZE = 500       # characters per chunk
CHUNK_OVERLAP = 100    # overlap between consecutive chunks
INDEX_DIR = Path("index")
EMBED_MODEL = "all-MiniLM-L6-v2"


def extract_text(pdf_path: Path) -> list[dict]:
    """Return list of {page, text} dicts from the PDF."""
    doc = fitz.open(pdf_path)
    pages = []
    for i, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if text:
            pages.append({"page": i, "text": text})
    doc.close()
    return pages


def chunk_pages(pages: list[dict]) -> list[dict]:
    """Split page texts into overlapping character-level chunks."""
    chunks = []
    for p in pages:
        text = p["text"]
        start = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({"page": p["page"], "text": chunk_text})
            start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def build_index(chunks: list[dict]) -> None:
    """Embed chunks and save FAISS index + metadata."""
    INDEX_DIR.mkdir(exist_ok=True)

    console.print(f"[bold cyan]Loading embedding model:[/] {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL)

    texts = [c["text"] for c in chunks]
    console.print(f"[bold cyan]Embedding[/] {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    embeddings = embeddings.astype(np.float32)

    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner-product == cosine after normalisation
    index.add(embeddings)

    faiss.write_index(index, str(INDEX_DIR / "chemistry.index"))
    with open(INDEX_DIR / "chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    console.print(f"[bold green]Index saved[/] -> {INDEX_DIR}/  ({len(chunks)} chunks, dim={dim})")


def main():
    if len(sys.argv) < 2:
        console.print("[red]Usage:[/] python ingest.py <path/to/chemistry.pdf>")
        sys.exit(1)

    pdf_path = Path(sys.argv[1])
    if not pdf_path.exists():
        console.print(f"[red]File not found:[/] {pdf_path}")
        sys.exit(1)

    console.print(f"[bold]Ingesting:[/] {pdf_path.name}")
    pages = extract_text(pdf_path)
    console.print(f"  Extracted text from {len(pages)} pages")

    chunks = chunk_pages(pages)
    console.print(f"  Created {len(chunks)} chunks")

    build_index(chunks)


if __name__ == "__main__":
    main()
