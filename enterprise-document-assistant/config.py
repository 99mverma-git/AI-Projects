"""
=========================================================
APPLICATION SETTINGS
=========================================================

Every setting can be overridden with an environment
variable, so you can switch models without editing code:

    AGENT_MODEL=llama3.1:8b uvicorn main:app --reload

OLLAMA_URL      Where Ollama is running.
EMBED_MODEL     Embedding model used for RAG indexing/search.
LLM_MODEL       Model used by the simple /ask endpoint.
AGENT_MODEL     Model used by the agent. It MUST support
                tool calling (qwen2.5, qwen3, llama3.1,
                llama3.2:3b, mistral-nemo, ...).
AGENT_MAX_STEPS Maximum tool-calling rounds per user message.
DATA_DIR        Where documents, versions, sessions and the
                vector database are stored.

Advanced RAG (see rag/ and README "Advanced RAG"):
CHUNK_SIZE      Target characters per chunk (default 800).
CHUNK_OVERLAP   Characters of overlap between chunks (default 150).
RERANKER        auto | cross-encoder | none. "auto" uses the
                local cross-encoder if sentence-transformers is
                installed (pip install -r requirements-rerank.txt).
RERANK_MODEL    Hugging Face cross-encoder model name.
QUERY_REWRITE   true/false: let the LLM rewrite questions into
                search queries for /ask and /search.
REWRITE_MODEL   Model used for query rewriting (default LLM_MODEL).
OCR_ENABLED     true/false: OCR scanned PDF pages with Tesseract
                (needs `brew install tesseract`).
=========================================================
"""

import os
from pathlib import Path


OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")

EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:1b")
AGENT_MODEL = os.getenv("AGENT_MODEL", "qwen2.5:7b")

AGENT_MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "6"))
AGENT_TEMPERATURE = float(os.getenv("AGENT_TEMPERATURE", "0"))
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "300"))



def _flag(name, default):
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


# --- Chunking ---------------------------------------------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
LEGACY_CHUNK_OVERLAP = 100  # fixed-size chunks made before v4.0

# --- Retrieval --------------------------------------------
RETRIEVAL_CANDIDATES = int(os.getenv("RETRIEVAL_CANDIDATES", "20"))
RRF_K = int(os.getenv("RRF_K", "60"))
RERANKER = os.getenv("RERANKER", "auto").strip().lower()
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
QUERY_REWRITE = _flag("QUERY_REWRITE", "true")
REWRITE_MODEL = os.getenv("REWRITE_MODEL", "") or LLM_MODEL

# --- Ingestion --------------------------------------------
OCR_ENABLED = _flag("OCR_ENABLED", "true")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))
PAGE_CHARS = 3000  # size of a "section" for formats without real pages

DATA_DIR = Path(os.getenv("DATA_DIR", "."))
UPLOAD_DIR = DATA_DIR / "uploads"
DOCUMENT_DIR = DATA_DIR / "documents"
SESSION_DIR = DATA_DIR / "sessions"
CHROMA_DIR = DATA_DIR / "chroma_db"

COLLECTION_NAME = "enterprise_documents"
