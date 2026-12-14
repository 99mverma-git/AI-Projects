"""
A scripted fake LLM for tests.

WHY
    Real LLMs are slow, cost money (or need Ollama running)
    and give slightly different answers each time. Tests must
    be fast and deterministic. So we script exactly what the
    "LLM" says, and test OUR code: routing, tools, approval
    flow, memory, API responses.

HOW
    ScriptedLLM(replies=[...], structured=[...])
      - .invoke() returns the next AIMessage from `replies`
        (it can contain tool_calls, like a real model would).
      - .bind_tools() returns itself, so create_agent() works.
      - .with_structured_output(Schema) returns a runnable that
        pops the next object from `structured`.
"""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import PrivateAttr


class ScriptedLLM(BaseChatModel):
    _replies: list = PrivateAttr(default_factory=list)
    _structured: list = PrivateAttr(default_factory=list)
    seen: list = []                     # every prompt the fake received
    structured_seen: list = []          # (schema name, messages) for structured calls

    def __init__(self, replies=None, structured=None, **kwargs):
        super().__init__(**kwargs)
        self._replies = list(replies or [])
        self._structured = list(structured or [])
        self.seen = []
        self.structured_seen = []

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.seen.append(messages)
        if not self._replies:
            raise AssertionError("ScriptedLLM ran out of replies")
        reply = self._replies.pop(0)
        if isinstance(reply, str):
            reply = AIMessage(content=reply)
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def bind_tools(self, tools, **kwargs: Any):
        return self

    def with_structured_output(self, schema, **kwargs: Any):
        def _next(_messages):
            self.structured_seen.append((schema.__name__, _messages))
            if not self._structured:
                raise AssertionError("ScriptedLLM ran out of structured outputs")
            item = self._structured.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return RunnableLambda(_next)


def tool_call(name: str, args: dict | None = None, call_id: str = "call_1") -> AIMessage:
    """An AIMessage asking to call a tool, like a real model's reply."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args or {}, "id": call_id}])
