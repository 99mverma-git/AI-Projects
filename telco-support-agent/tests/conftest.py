import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402
from langchain_core.vectorstores import InMemoryVectorStore  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from app import config, database  # noqa: E402
from app.graph import build_graph  # noqa: E402
from app.rag import load_and_split  # noqa: E402
from app.service import SupportService  # noqa: E402


@pytest.fixture(autouse=True)
def temp_data(tmp_path, monkeypatch):
    """Every test gets its own fresh database file."""
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "telco.db")
    database.init_db()
    yield


@pytest.fixture
def vector_store():
    """In-memory vector store with fake (but deterministic) embeddings:
    no Ollama needed. Real retrieval quality is tested in evals, not here."""
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=64))
    store.add_documents(load_and_split())
    return store


@pytest.fixture
def make_service(vector_store):
    def _make(llm):
        graph = build_graph(llm, vector_store, InMemorySaver())
        return SupportService(graph)
    return _make
