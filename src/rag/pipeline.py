"""Question -> retrieve -> grounded prompt -> answer with citations."""
import re

from . import config
from .llm import generate
from .retrieval import Retriever

GROUNDED_SYSTEM = f"""You are an assistant for IIIT Raichur students. Answer ONLY using the numbered context passages below.
Rules:
- Cite the passages you used like [1] or [2][3] right after each claim.
- If the context does not contain the answer, reply exactly: "{config.REFUSAL}"
- Do not use outside knowledge. Do not guess numbers, dates or fees.
- Be concise."""

PLAIN_SYSTEM = "You are an assistant answering questions about IIIT Raichur (Indian Institute of Information Technology Raichur). Be concise."


def _tidy(text: str) -> str:
    """Normalise citation brackets (the model sometimes emits fullwidth-bracket citations) and odd unicode spaces."""
    lb, rb, dag = chr(0x3010), chr(0x3011), chr(0x2020)
    text = re.sub(lb + r"(\d+)(?:" + dag + "[^" + rb + "]*)?" + rb, lambda m: "[" + m.group(1) + "]", text)
    for ch in (chr(0x202F), chr(0xA0)):
        text = text.replace(ch, " ")
    return text



def build_context(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{i}] (source: {c['doc']}, page {c['page']})\n{c['text']}" for i, c in enumerate(chunks, 1))


def answer(question: str, retriever: Retriever, mode: str = "hybrid", k: int = None) -> dict:
    chunks = retriever.search(question, mode=mode, k=k)
    if not chunks:
        return {"answer": config.REFUSAL, "sources": []}
    user = f"Context:\n{build_context(chunks)}\n\nQuestion: {question}"
    return {"answer": _tidy(generate(GROUNDED_SYSTEM, user)), "sources": chunks}


def answer_plain(question: str) -> dict:
    """No-retrieval baseline for the RAG vs plain-LLM experiment."""
    return {"answer": generate(PLAIN_SYSTEM, question), "sources": []}
