"""
Chat sessions.

A session belongs to one document and stores:
- the conversation (user / assistant turns, with tool traces)
- edits the agent has proposed but the user has not yet applied

Sessions are JSON files so they survive restarts.
"""

import json
import re
import uuid
from datetime import datetime, timezone

import config


class SessionNotFound(Exception):
    pass


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _path(session_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", session_id or ""):
        raise SessionNotFound(session_id)
    return config.SESSION_DIR / f"{session_id}.json"


def create_session(document_id):
    session = {
        "session_id": str(uuid.uuid4()),
        "document_id": document_id,
        "created_at": _now(),
        "turns": [],
        "pending_edits": {},
        "next_edit_number": 1,
    }
    save_session(session)
    return session


def load_session(session_id):
    path = _path(session_id)
    if not path.exists():
        raise SessionNotFound(session_id)
    return json.loads(path.read_text(encoding="utf-8"))


def save_session(session):
    path = _path(session["session_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(session, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def history_messages(session, max_turns=10):
    """The last few turns as plain chat messages for the LLM."""

    messages = []
    for turn in session["turns"][-max_turns:]:
        messages.append({"role": turn["role"], "content": turn["content"]})
    return messages
