"""
=========================================================
DOCUMENT AGENT (agentic RAG with tool calling)
=========================================================

Plain RAG always does: retrieve -> answer.
An AGENT decides for itself what to do next:

    user message
        |
        v
    LLM (with tool schemas) --- wants a tool? --- no ---> final answer
        ^                            |
        |                           yes
        |                            v
        +---- tool result <---- run tool (search, read, edit, ...)

The loop runs until the model answers in plain text or
AGENT_MAX_STEPS is reached. Each step is recorded so the
API can show exactly how the answer was produced.
=========================================================
"""

import json
import re

import config
import document_store
import ollama_client

from . import sessions
from .prompts import build_system_prompt
from .tools import ToolBox, to_message_content, tool_schemas


TOOL_NAMES = {t["function"]["name"] for t in tool_schemas(library_search=True)}


def _parse_arguments(arguments):
    if isinstance(arguments, str):
        try:
            return json.loads(arguments or "{}")
        except json.JSONDecodeError:
            return {}
    return arguments or {}


def _extract_tool_calls(message):
    """
    Return [(name, arguments)] from an assistant message.

    Some small local models write the tool call as JSON in the
    message text instead of using `tool_calls`; we accept that too.
    """

    calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function", {})
        calls.append((function.get("name"), _parse_arguments(function.get("arguments"))))

    if calls:
        return calls

    content = (message.get("content") or "").strip()
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content)

    if content.startswith("{") and content.endswith("}"):
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            return []
        name = data.get("name")
        if name in TOOL_NAMES:
            args = data.get("arguments", data.get("parameters", {}))
            return [(name, _parse_arguments(args))]

    return []


def _preview(result, limit=300):
    text = to_message_content(result)
    return text if len(text) <= limit else text[:limit] + "..."


class DocumentAgent:

    def __init__(self, model=None, max_steps=None, chat_fn=None):
        self.model = model or config.AGENT_MODEL
        self.max_steps = max_steps or config.AGENT_MAX_STEPS
        # chat_fn is injectable so tests can run without Ollama.
        self.chat_fn = chat_fn or ollama_client.chat

    def run(self, session, user_message, auto_apply=False, library_search=False):
        meta = document_store.get_document(session["document_id"])
        toolbox = ToolBox(session, library_search=library_search)
        schemas = tool_schemas(library_search)

        messages = [
            {
                "role": "system",
                "content": build_system_prompt(
                    meta, session["pending_edits"], auto_apply, library_search
                ),
            },
            *sessions.history_messages(session),
            {"role": "user", "content": user_message},
        ]

        steps = []
        answer = None

        for _ in range(self.max_steps):
            reply = self.chat_fn(messages, tools=schemas, model=self.model)
            calls = _extract_tool_calls(reply)

            if not calls:
                answer = (reply.get("content") or "").strip()
                break

            messages.append({
                "role": "assistant",
                "content": reply.get("content") or "",
                "tool_calls": [
                    {"function": {"name": name, "arguments": args}}
                    for name, args in calls
                ],
            })

            for name, args in calls:
                result = toolbox.run(name, args)
                steps.append({
                    "tool": name,
                    "arguments": args,
                    "result_preview": _preview(result),
                })
                messages.append({
                    "role": "tool",
                    "tool_name": name,
                    "content": to_message_content(result),
                })

            # Persist proposed/applied edits right away.
            sessions.save_session(session)

        if answer is None:
            # Out of steps: ask for a final answer without tools.
            messages.append({
                "role": "user",
                "content": "Stop using tools now and give your best final answer.",
            })
            reply = self.chat_fn(messages, tools=None, model=self.model)
            answer = (reply.get("content") or "").strip()

        if not answer:
            answer = "I could not produce an answer. Please rephrase your request."

        # Save the turn so follow-up questions have context.
        session["turns"].append({"role": "user", "content": user_message})
        session["turns"].append({
            "role": "assistant",
            "content": answer,
            "steps": steps,
        })
        sessions.save_session(session)

        latest = document_store.get_document(session["document_id"])

        return {
            "session_id": session["session_id"],
            "document_id": session["document_id"],
            "answer": answer,
            "steps": steps,
            "sources": _unique_sources(toolbox.sources),
            "pending_edits": list(session["pending_edits"].values()),
            "applied_edits": toolbox.applied,
            "current_version": latest["current_version"],
        }


def _unique_sources(sources):
    seen, unique = set(), []
    for source in sources:
        key = (
            source["type"], source.get("document_id"),
            source["page_number"], source.get("chunk_index"),
        )
        if key not in seen:
            seen.add(key)
            unique.append(source)
    return unique
