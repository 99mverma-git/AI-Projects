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

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

DATA_DIR = Path(os.getenv("DATA_DIR", "."))
UPLOAD_DIR = DATA_DIR / "uploads"
DOCUMENT_DIR = DATA_DIR / "documents"
SESSION_DIR = DATA_DIR / "sessions"
CHROMA_DIR = DATA_DIR / "chroma_db"

COLLECTION_NAME = "enterprise_documents"
