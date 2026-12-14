"""
=========================================================
STEP 2 - THE LLM AND EMBEDDINGS FACTORY
=========================================================

WHAT
    Two small functions:
        get_llm()        -> the chat model used by all agents
        get_embeddings() -> the embedding model used by RAG

WHY
    - Only this file knows which vendor we use. Every other
      file just calls get_llm(). Swapping Ollama for Groq
      (or OpenAI later) is a config change, not a rewrite.
    - Tests can pass a fake model instead, so the whole
      graph can be tested without any LLM running.

HOW
    LangChain's init_chat_model("provider:model") returns a
    standard chat model object. Whatever the provider, it has
    the same methods:
        .invoke(messages)               -> AIMessage
        .bind_tools(tools)              -> model that can call tools
        .with_structured_output(Schema) -> model that returns a
                                           Pydantic object
    That shared interface is why the rest of the code is
    provider-independent.
=========================================================
"""

from functools import lru_cache

from langchain.chat_models import init_chat_model
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from app import config


@lru_cache(maxsize=1)
def get_llm() -> BaseChatModel:
    """Create the chat model once and reuse it (lru_cache)."""

    kwargs = {"temperature": config.LLM_TEMPERATURE}
    if config.LLM_PROVIDER == "ollama":
        kwargs["base_url"] = config.OLLAMA_URL

    # e.g. "ollama:qwen2.5:7b" or "groq:llama-3.3-70b-versatile"
    return init_chat_model(f"{config.LLM_PROVIDER}:{config.LLM_MODEL}", **kwargs)


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    """Local embeddings through Ollama (free, no API key)."""

    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_URL)
