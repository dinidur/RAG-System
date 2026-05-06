"""
Retriever: load FAISS index and return top-k chunks for a query.
"""

import pickle
from pathlib import Path

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

INDEX_DIR = Path("index")
EMBED_MODEL = "all-MiniLM-L6-v2"
_model: SentenceTransformer | None = None
_index: faiss.Index | None = None
_chunks: list[dict] | None = None


def _load():
    global _model, _index, _chunks
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
    if _index is None:
        index_path = INDEX_DIR / "chemistry.index"
        chunks_path = INDEX_DIR / "chunks.pkl"
        if not index_path.exists():
            raise FileNotFoundError(
                "Index not found. Run `python ingest.py <pdf>` first."
            )
        _index = faiss.read_index(str(index_path))
        with open(chunks_path, "rb") as f:
            _chunks = pickle.load(f)


def retrieve(query: str, top_k: int = 5) -> list[dict]:
    """Return top_k most relevant chunks for the query."""
    _load()
    vec = _model.encode([query], convert_to_numpy=True).astype(np.float32)
    faiss.normalize_L2(vec)
    scores, indices = _index.search(vec, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        chunk = dict(_chunks[idx])
        chunk["score"] = float(score)
        results.append(chunk)
    return results
