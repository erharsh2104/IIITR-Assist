"""Fixed-size character chunks with overlap. Chunks never cross page boundaries,
so every citation points to an exact page."""
from dataclasses import asdict, dataclass

from .ingest import Page


@dataclass
class Chunk:
    chunk_id: int
    doc: str
    category: str
    page: int
    text: str

    def to_dict(self):
        return asdict(self)


def _split(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    out, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # prefer to break at a paragraph / sentence / space near the end of the window
            window = text[start:end]
            for sep in ("\n\n", ". ", "\n", " "):
                cut = window.rfind(sep)
                if cut > size * 0.5:
                    end = start + cut + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        # begin the next chunk at a word boundary, not mid-word
        while start < end and not text[start - 1].isspace():
            start += 1
    return out


def chunk_pages(pages: list[Page], size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for p in pages:
        for piece in _split(p.text, size, overlap):
            chunks.append(Chunk(len(chunks), p.doc, p.category, p.page, piece))
    return chunks
