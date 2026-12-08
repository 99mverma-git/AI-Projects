"""
Agentic layer of the Enterprise Document Assistant.

    sessions.py   conversation history + pending edits (persisted)
    edits.py      propose / apply / discard edits (shared by agent and API)
    tools.py      the tools the LLM can call
    prompts.py    system prompt
    document_agent.py  the reason -> act -> observe loop
"""

from .document_agent import DocumentAgent

__all__ = ["DocumentAgent"]
