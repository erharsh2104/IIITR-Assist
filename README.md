# IIITR-Assist

Evidence-grounded RAG chatbot over IIIT Raichur academic documents (see `IIITR_RAG_Chatbot_Presentation.pdf`).

## Layout
```
data/pdfs/        <- PUT ALL IIIT RAICHUR PDFs HERE (sub-folders allowed, e.g. regulations/, syllabus/, fees/)
src/rag/          ingest, chunking, indexing, retrieval (dense/BM25/hybrid), llm (Groq), pipeline
scripts/          build_index.py
app.py            Streamlit UI
index/, cache/    generated (index files, cached LLM responses)
```

## Setup
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # then put your GROQ_API_KEY in .env
```

## Adding documents (now or later)
1. Copy PDFs into `data/pdfs/` (or use "Add PDFs" in the app sidebar).
2. Rebuild: `python scripts/build_index.py` (or click **Rebuild index** in the app).
   The app warns you automatically when the folder changed since the last build.

## Run
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Experiments
Build several chunk sizes: `python scripts/build_index.py --chunk-sizes 400 800 1200`
Each gets its own folder under `index/`.
