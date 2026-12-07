# IIITR-Assist

Evidence-grounded RAG chatbot over IIIT Raichur academic documents (see `IIITR_RAG_Chatbot_Presentation.pdf`).

## About
IIITR-Assist answers student questions about fees, hostel rules, mess menu, academic calendar and exam timetables using only the official IIIT Raichur PDFs.
- **Retrieval:** PDFs are split into chunks, embedded (all-MiniLM-L6-v2, FAISS) and searched with dense, BM25 or hybrid (Reciprocal Rank Fusion) retrieval.
- **Answers:** the top passages are sent to an LLM (Groq), which must cite them as [1], [2] and refuses when the context has no answer.
- **Interface:** a Streamlit chat app with source viewing, retrieval-mode settings and a button to rebuild the index.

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
