"""Central configuration. Override any value through environment variables / .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

# Folder that holds the IIIT Raichur PDFs. Drop new PDFs here (sub-folders are fine)
# and re-run the indexer (or press "Rebuild index" in the app).
PDF_DIR = Path(os.getenv("PDF_DIR", ROOT / "data" / "pdfs"))
INDEX_DIR = Path(os.getenv("INDEX_DIR", ROOT / "index"))
CACHE_DIR = Path(os.getenv("CACHE_DIR", ROOT / "cache"))

# Chunking (characters). Compare 2-3 sizes in the experiments.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))

# Retrieval
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
TOP_K = int(os.getenv("TOP_K", 5))
RRF_K = 60

# LLM (Groq). Pin the model name so results are reproducible.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
TEMPERATURE = 0.0

REFUSAL = "I don't know based on the available IIIT Raichur documents."
