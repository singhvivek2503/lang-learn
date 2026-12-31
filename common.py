"""Shared helpers used by every lab.

Run labs from the repo root as modules so this file is importable, e.g.:
    python -m labs.lab01_models_prompts.main
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document

load_dotenv()  # loads ANTHROPIC_API_KEY, LANGSMITH_* etc. from .env

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "handbook"
MODEL = os.getenv("LAB_MODEL", "anthropic:claude-opus-5-6")
TODAY = "2026-12-31"  # fixed "today" so policy answers (30-day windows etc.) are reproducible


def get_model(**kwargs):
    """Return a LangChain chat model.

    init_chat_model takes "<provider>:<model-id>" and returns the provider's
    BaseChatModel subclass (ChatAnthropic here). Every chat model shares the same
    Runnable interface: invoke / stream / batch / ainvoke / bind_tools / with_structured_output.
    """
    kwargs.setdefault("max_tokens", 16000)
    return init_chat_model(MODEL, **kwargs)


def load_handbook() -> list[Document]:
    """Load the fictional company handbook as one Document per file."""
    return [
        Document(page_content=p.read_text(encoding="utf-8"), metadata={"source": p.name})
        for p in sorted(DATA_DIR.glob("*.md"))
    ]


_WORD = re.compile(r"[a-z0-9$]+")


def keyword_search(query: str, k: int = 3) -> list[Document]:
    """Tiny no-embeddings search: split docs into paragraphs, rank by word overlap.

    Good enough for tools in labs 02/07/10/11; lab 03 replaces it with real embeddings.
    """
    terms = {w for w in _WORD.findall(query.lower()) if len(w) > 2}
    scored: list[tuple[int, Document]] = []
    for doc in load_handbook():
        for para in doc.page_content.split("\n\n"):
            score = len(terms & set(_WORD.findall(para.lower())))
            if score:
                scored.append((score, Document(page_content=para.strip(), metadata=doc.metadata)))
    scored.sort(key=lambda s: s[0], reverse=True)
    return [d for _, d in scored[:k]]


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(f"[{d.metadata['source']}]\n{d.page_content}" for d in docs)
