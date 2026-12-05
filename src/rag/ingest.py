"""Read every PDF under PDF_DIR (recursively) and return cleaned per-page text."""
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from . import config


@dataclass
class Page:
    doc: str        # file name, used as the citation label
    category: str   # first sub-folder under PDF_DIR ("" if file is at the top level)
    page: int       # 1-based page number
    text: str


def list_pdfs(pdf_dir: Path = None) -> list[Path]:
    pdf_dir = Path(pdf_dir or config.PDF_DIR)
    return sorted(p for p in pdf_dir.rglob("*.pdf") if p.is_file())


def fingerprint(pdf_dir: Path = None) -> str:
    """Hash of (relative path, size, mtime) for all PDFs. Changes when files are added/edited/removed."""
    pdf_dir = Path(pdf_dir or config.PDF_DIR)
    h = hashlib.sha1()
    for p in list_pdfs(pdf_dir):
        st = p.stat()
        h.update(f"{p.relative_to(pdf_dir)}|{st.st_size}|{int(st.st_mtime)}".encode())
    return h.hexdigest()


def clean(text: str) -> str:
    text = text.replace(chr(0xAD), "")  # soft hyphens
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)    # re-join words hyphenated at line end
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_DATE = re.compile(r"\d{1,2}[-/]\d{1,2}[-/]\d{2,4}")


def _render_table(table) -> str:
    """One line per row: 'cell | cell | cell'. Merged date cells (None) are filled down so every
    exam-timetable row carries its own date."""
    lines, last_date = [], ""
    for row in table.extract():
        cells = [" ".join((c or "").split()) for c in row]
        if not any(cells):
            continue
        if _DATE.search(cells[0]):
            last_date = cells[0]
        elif not cells[0] and last_date and sum(bool(c) for c in cells) >= 3:
            cells[0] = last_date
        lines.append(" | ".join(c for c in cells if c))
    return "\n".join(lines)


def _chars_text(page, skip_rects, ytol: float = 3.0):
    """Rebuild text line-by-line from character positions. Some PDFs store each line as two clipped,
    overlapping halves ('rep' + 'port'); dropping the duplicated overlap chars repairs them.
    Returns (text, number_of_overlaps_removed)."""
    chars = []
    for b in page.get_text("rawdict")["blocks"]:
        for ln in b.get("lines", []):
            for s in ln["spans"]:
                for c in s["chars"]:
                    x0, y0, x1, y1 = c["bbox"]
                    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                    if any(r.contains(pymupdf.Point(cx, cy)) for r in skip_rects):
                        continue
                    chars.append((c["c"], x0, cy))
    chars.sort(key=lambda c: (c[2], c[1]))
    lines, cur = [], []
    for c in chars:
        if cur and abs(c[2] - cur[0][2]) > ytol:
            lines.append(cur)
            cur = []
        cur.append(c)
    if cur:
        lines.append(cur)
    out, dups = [], 0
    for ln in lines:
        ln.sort(key=lambda c: c[1])
        kept = []
        for c in ln:
            if kept and c[0] == kept[-1][0] and abs(c[1] - kept[-1][1]) < 1.0 and c[0] != " ":
                dups += 1
                continue
            kept.append(c)
        out.append("".join(c[0] for c in kept).strip())
    return "\n".join(l for l in out if l), dups


def extract_page_text(page) -> str:
    """Body text (tables excluded) + tables rendered row-by-row."""
    try:
        tables = page.find_tables().tables
    except Exception:
        tables = []
    rects = [pymupdf.Rect(t.bbox) for t in tables]

    rebuilt, dups = _chars_text(page, rects)
    if dups > 0:      # clipped / overlapping text layer -> use the repaired version
        body = rebuilt
    else:             # normal page: regular block text, minus anything inside a table
        body = "\n".join(
            b[4] for b in page.get_text("blocks", sort=True)
            if b[6] == 0 and not any(r.contains(pymupdf.Point((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)) for r in rects)
        )
    parts = [body] + [_render_table(t) for t in tables]
    return "\n\n".join(p for p in parts if p.strip())


def load_pages(pdf_dir: Path = None) -> list[Page]:
    pdf_dir = Path(pdf_dir or config.PDF_DIR)
    pages: list[Page] = []
    for path in list_pdfs(pdf_dir):
        rel = path.relative_to(pdf_dir)
        category = rel.parts[0] if len(rel.parts) > 1 else ""
        try:
            with pymupdf.open(path) as pdf:
                for i, pg in enumerate(pdf, start=1):
                    text = clean(extract_page_text(pg))
                    if text:
                        pages.append(Page(path.name, category, i, text))
        except Exception as e:  # corrupt / encrypted file should not stop the whole run
            print(f"[ingest] skipped {rel}: {e}")
    return pages
