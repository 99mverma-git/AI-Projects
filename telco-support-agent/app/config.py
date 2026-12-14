"""
=========================================================
STEP 1 - APPLICATION SETTINGS
=========================================================

WHAT
    Every setting the app needs, in one place.

WHY
    - You can switch the LLM (Ollama <-> Groq) or a model
      name with an environment variable, without touching
      code. Clients change vendors often; the agent code
      should not care which vendor is behind it.
    - Secrets (API keys) never live in code. They come
      from the environment or a local .env file that is
      git-ignored.

HOW
    python-dotenv loads ".env" (if it exists) into the
    environment, then we read each value with a default.

    Examples:
        LLM_PROVIDER=ollama LLM_MODEL=qwen2.5:7b  (free, local)
        LLM_PROVIDER=groq   LLM_MODEL=llama-3.3-70b-versatile
                            GROQ_API_KEY=...       (free tier)
=========================================================
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the project root (one level above app/).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# ---------- LLM ----------
# "ollama" runs models on your machine (no key, no limits).
# "groq" is a hosted API with a free tier (needs GROQ_API_KEY).
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")

# The model MUST support tool calling (qwen2.5, qwen3,
# llama3.1, gpt-oss on Ollama; llama-3.3-70b-versatile on Groq).
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))

# ---------- Embeddings (RAG) ----------
# Embeddings always run locally through Ollama, so RAG is free.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# ---------- RAG ----------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "600"))      # characters
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
RETRIEVE_K = int(os.getenv("RETRIEVE_K", "4"))
COLLECTION_NAME = "telco_policies"

# ---------- Agent safety limits ----------
# Max steps a specialist agent may take (LLM call + tool call
# each count). Stops an agent that keeps calling tools forever.
AGENT_RECURSION_LIMIT = int(os.getenv("AGENT_RECURSION_LIMIT", "10"))

# ---------- Source documents (part of the repo) ----------
POLICY_DIR = Path(os.getenv("POLICY_DIR", PROJECT_ROOT / "data" / "policies"))

# ---------- Runtime storage (generated, git-ignored) ----------
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
DB_PATH = DATA_DIR / "telco.db"                  # mock customer data
CHECKPOINT_DB_PATH = DATA_DIR / "checkpoints.db"  # conversation memory
CHROMA_DIR = DATA_DIR / "chroma_db"               # vector store
