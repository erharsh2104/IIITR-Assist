"""Build and save the dense (FAISS) data. BM25 is rebuilt from chunks.json at load time (fast).

Each chunk size gets its own folder (index/cs800_ov150/) so experiments can compare them."""
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from . import config
from .chunking import chunk_pages
from .ingest import fingerprint, load_pages

_model = None


def get_embedder() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(config.EMBED_MODEL)
    return _model


def index_path(chunk_size: int, overlap: int) -> Path:
    return Path(config.INDEX_DIR) / f"cs{chunk_size}_ov{overlap}"


def is_stale(chunk_size: int = None, overlap: int = None) -> bool:
    """True if the index is missing or the PDF folder changed since it was built."""
    chunk_size = chunk_size or config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    meta = index_path(chunk_size, overlap) / "meta.json"
    if not meta.exists():
        return True
    return json.loads(meta.read_text())["fingerprint"] != fingerprint()


def build_index(chunk_size: int = None, overlap: int = None) -> dict:
    chunk_size = chunk_size or config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap

    pages = load_pages()
    if not pages:
        raise RuntimeError(f"No readable PDFs found in {config.PDF_DIR}. Add PDFs there first.")
    chunks = chunk_pages(pages, chunk_size, overlap)

    emb = get_embedder().encode(
        [c.text for c in chunks], batch_size=64, show_progress_bar=True,
        normalize_embeddings=True, convert_to_numpy=True,
    ).astype("float32")
    index = faiss.IndexFlatIP(emb.shape[1])  # inner product == cosine on normalised vectors
    index.add(emb)

    out = index_path(chunk_size, overlap)
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out / "faiss.index"))
    (out / "chunks.json").write_text(
        json.dumps([c.to_dict() for c in chunks], ensure_ascii=False), encoding="utf-8")
    meta = {
        "fingerprint": fingerprint(), "chunk_size": chunk_size, "overlap": overlap,
        "embed_model": config.EMBED_MODEL, "num_pages": len(pages),
        "num_chunks": len(chunks), "num_docs": len({p.doc for p in pages}),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta
