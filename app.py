"""Streamlit UI:  streamlit run app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st
import streamlit.components.v1 as components

from rag import config
from rag.indexing import build_index, is_stale
from rag.ingest import list_pdfs
from rag.pipeline import answer, answer_plain
from rag.retrieval import Retriever

st.set_page_config(page_title="IIITR-Assist", page_icon="🎓", initial_sidebar_state="expanded")
# Keep the sidebar permanently open on desktop-width screens:
# 1) hide the button that collapses it, and
# 2) re-open it if Streamlit restored a saved "collapsed" state (it persists that in localStorage,
#    and auto-collapses below 768px) -- the script clicks the expand button when the window is wide.
st.markdown(
    "<style>[data-testid='stSidebarCollapseButton'], [data-testid='collapsedControl'] {display: none;}</style>",
    unsafe_allow_html=True,
)
components.html(
    """<script>
    const p = window.parent;
    if (!p.__sidebarKeeper) {
      p.__sidebarKeeper = setInterval(() => {
        const btn = p.document.querySelector('[data-testid="stExpandSidebarButton"]');
        if (btn && p.innerWidth >= 768) btn.click();
      }, 500);
    }
    </script>""",
    height=0,
)
st.title("🎓 IIITR-Assist")
st.caption("Answers come only from the official documents, with sources.")

config.PDF_DIR.mkdir(parents=True, exist_ok=True)


@st.cache_resource(show_spinner="Loading index...")
def load_retriever():  # cache is cleared after every index rebuild
    return Retriever()


# ---- sidebar: documents + settings ----
with st.sidebar:
    st.header("Documents")
    pdfs = list_pdfs()
    st.write(f"**{len(pdfs)}** PDF(s) in `{config.PDF_DIR.name}/`")
    with st.expander("Show files"):
        for p in pdfs:
            st.text(str(p.relative_to(config.PDF_DIR)))

    uploads = st.file_uploader("Add PDFs", type="pdf", accept_multiple_files=True)
    if uploads and st.button("Save uploaded PDFs"):
        for f in uploads:
            (config.PDF_DIR / f.name).write_bytes(f.getbuffer())
        st.success(f"Saved {len(uploads)} file(s). Now rebuild the index.")
        st.rerun()

    stale = is_stale()
    if stale:
        st.warning("Index is missing or out of date with the PDF folder.")
    if st.button("Rebuild index", type="primary" if stale else "secondary"):
        with st.spinner("Indexing PDFs..."):
            meta = build_index()
        st.cache_resource.clear()
        st.success(f"Indexed {meta['num_docs']} docs / {meta['num_chunks']} chunks.")
        st.rerun()

    st.header("Settings")
    mode = st.radio("Retrieval", ["hybrid", "dense", "bm25"])
    k = st.slider("Top-k passages", 1, 10, config.TOP_K)
    use_rag = st.toggle("Use retrieval (RAG)", value=True)
    st.caption(f"LLM: Groq · {config.GROQ_MODEL}")

# ---- chat ----
if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])

question = st.chat_input("Ask about regulations, fees, syllabus, hostel, exams...")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            if use_rag:
                res = answer(question, load_retriever(), mode=mode, k=k)
            else:
                res = answer_plain(question)
        except FileNotFoundError:
            st.error("No index yet. Add PDFs to data/pdfs/ and click 'Rebuild index'.")
            st.stop()
        except Exception as e:
            st.error(str(e))
            st.stop()

        st.markdown(res["answer"])
        if res["sources"]:
            with st.expander("Sources"):
                for i, s in enumerate(res["sources"], 1):
                    st.markdown(f"**[{i}] {s['doc']} — page {s['page']}**")
                    st.text(s["text"][:500] + ("..." if len(s["text"]) > 500 else ""))
    st.session_state.history.append({"role": "assistant", "content": res["answer"]})
