"""Build the index from every PDF in data/pdfs/.

    python scripts/build_index.py                      # default chunk size from config
    python scripts/build_index.py --chunk-sizes 400 800 1200   # one index per size (for experiments)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag import config
from rag.indexing import build_index
from rag.ingest import list_pdfs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-sizes", type=int, nargs="+", default=[config.CHUNK_SIZE])
    ap.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP)
    args = ap.parse_args()

    pdfs = list_pdfs()
    print(f"Found {len(pdfs)} PDF(s) in {config.PDF_DIR}")
    for p in pdfs:
        print("  -", p.relative_to(config.PDF_DIR))
    if not pdfs:
        sys.exit("Add IIIT Raichur PDFs to that folder and run again.")

    for size in args.chunk_sizes:
        meta = build_index(size, args.overlap)
        print(f"Built index: chunk_size={size}  chunks={meta['num_chunks']}  pages={meta['num_pages']}")


if __name__ == "__main__":
    main()
