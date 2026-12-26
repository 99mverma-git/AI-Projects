"""
Small wrapper around the Ollama REST API.

All network calls to Ollama go through this module, which
keeps model names and URLs in one place (see config.py)
and makes the rest of the code easy to test with a fake.
"""

import requests

import config


def generate_embeddings(texts):
    """Convert a list of strings into embedding vectors."""

    response = requests.post(
        f"{config.OLLAMA_URL}/api/embed",
        json={"model": config.EMBED_MODEL, "input": texts},
        timeout=config.OLLAMA_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()["embeddings"]


def generate_embedding(text):
    """Convert a single string into one embedding vector."""

    return generate_embeddings([text])[0]


def generate(prompt, model=None, options=None, format=None):
    """
    Single-shot text completion (used by /ask and query rewriting).
    Pass format="json" to force the model to reply with valid JSON.
    """

    payload = {
        "model": model or config.LLM_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": options or {},
    }
    if format:
        payload["format"] = format

    response = requests.post(
        f"{config.OLLAMA_URL}/api/generate",
        json=payload,
        timeout=config.OLLAMA_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()["response"].strip()


def chat(messages, tools=None, model=None, options=None):
    """
    Multi-turn chat with optional tool calling.

    Returns the assistant message dict, which may contain
    "content" and/or "tool_calls":

        {"role": "assistant", "content": "...",
         "tool_calls": [{"function": {"name": "...",
                                       "arguments": {...}}}]}
    """

    payload = {
        "model": model or config.AGENT_MODEL,
        "messages": messages,
        "stream": False,
        "options": options or {"temperature": config.AGENT_TEMPERATURE},
    }

    if tools:
        payload["tools"] = tools

    response = requests.post(
        f"{config.OLLAMA_URL}/api/chat",
        json=payload,
        timeout=config.OLLAMA_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()["message"]
