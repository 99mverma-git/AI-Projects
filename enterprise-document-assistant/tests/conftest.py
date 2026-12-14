"""
Shared fixtures. The suite runs WITHOUT Ollama: embeddings are
replaced by a deterministic bag-of-words vector, and the agent's
chat model is replaced by a scripted fake.
"""

import hashlib
import math
import re
import sys
from pathlib import Path

import pymupdf as fitz
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
import ollama_client  # noqa: E402
import vector_store  # noqa: E402


DIM = 128


def fake_embedding(text):
    vector = [0.0] * DIM
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        index = int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM
        vector[index] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(config, "DOCUMENT_DIR", tmp_path / "documents")
    monkeypatch.setattr(config, "SESSION_DIR", tmp_path / "sessions")
    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "chroma_db")
    monkeypatch.setattr(config, "COLLECTION_NAME", f"test_{tmp_path.name}")
    config.UPLOAD_DIR.mkdir(parents=True)
    vector_store.reset()

    # Never download models or call an LLM for rewriting in tests.
    from rag import reranker
    reranker.set_reranker(reranker.NoReranker())
    monkeypatch.setattr(config, "QUERY_REWRITE", False)

    monkeypatch.setattr(
        ollama_client, "generate_embeddings",
        lambda texts: [fake_embedding(t) for t in texts],
    )
    yield
    vector_store.reset()
    reranker.set_reranker(None)


PAGES = [
    "Employee Handbook\nAll employees receive 20 days of annual leave per year.\n"
    "Leave requests must be approved by a manager.",
    "Benefits\nEmployees receive medical insurance and a yearly performance bonus.\n"
    "Remote work is allowed two days per week.",
]


@pytest.fixture
def pdf_bytes():
    document = fitz.open()
    for text in PAGES:
        page = document.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    data = document.tobytes()
    document.close()
    return data


@pytest.fixture
def indexed_document():
    """A document registered and indexed directly (no HTTP)."""

    import document_store
    from indexing import index_pages

    document_id = "doc-test"
    index_pages(document_id, "handbook.pdf", PAGES)
    document_store.create_document(
        document_id, "handbook.pdf", config.UPLOAD_DIR / "x.pdf", PAGES
    )
    return document_id


class ScriptedChat:
    """Fake Ollama chat: returns pre-written assistant messages in order."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, messages, tools=None, model=None):
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools})
        return self.replies.pop(0)


def tool_call(name, **arguments):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def text(content):
    return {"role": "assistant", "content": content}
