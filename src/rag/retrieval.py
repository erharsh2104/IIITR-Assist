"""Dense, BM25 and hybrid (Reciprocal Rank Fusion) retrieval over a saved index."""
import json
import re

import faiss
from rank_bm25 import BM25Okapi

from . import config
from .indexing import get_embedder, index_path


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class Retriever:
    def __init__(self, chunk_size: int = None, overlap: int = None):
        chunk_size = chunk_size or config.CHUNK_SIZE
        overlap = config.CHUNK_OVERLAP if overlap is None else overlap
        path = index_path(chunk_size, overlap)
        if not (path / "faiss.index").exists():
            raise FileNotFoundError(f"No index at {path}. Run: python scripts/build_index.py")
        self.index = faiss.read_index(str(path / "faiss.index"))
        self.chunks = json.loads((path / "chunks.json").read_text(encoding="utf-8"))
        self.meta = json.loads((path / "meta.json").read_text())
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

    # each search returns a ranked list of chunk ids
    def _dense_ids(self, query: str, k: int) -> list[int]:
        q = get_embedder().encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        _, ids = self.index.search(q, k)
        return [int(i) for i in ids[0] if i >= 0]

    def _bm25_ids(self, query: str, k: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [i for i in order if scores[i] > 0]

    def search(self, query: str, mode: str = "hybrid", k: int = None) -> list[dict]:
        """mode: 'dense' | 'bm25' | 'hybrid'. Returns chunk dicts with a 'score' field."""
        k = k or config.TOP_K
        if mode == "dense":
            ids = self._dense_ids(query, k)
            scores = [1.0 / (r + 1) for r in range(len(ids))]
        elif mode == "bm25":
            ids = self._bm25_ids(query, k)
            scores = [1.0 / (r + 1) for r in range(len(ids))]
        elif mode == "hybrid":
            pool = max(k * 4, 20)
            fused: dict[int, float] = {}
            for ranked in (self._dense_ids(query, pool), self._bm25_ids(query, pool)):
                for rank, cid in enumerate(ranked):
                    fused[cid] = fused.get(cid, 0.0) + 1.0 / (config.RRF_K + rank + 1)
            top = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
            ids, scores = [i for i, _ in top], [s for _, s in top]
        else:
            raise ValueError(f"Unknown mode {mode!r}")
        return [{**self.chunks[i], "score": s} for i, s in zip(ids, scores)]
