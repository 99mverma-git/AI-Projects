"""
=========================================================
QUERY REWRITING + MULTI-QUERY EXPANSION
=========================================================

Users ask things like "and what about for contractors?".
That follow-up is useless as a search query on its own.
Before searching we ask a small local LLM to:

1. rewrite the question into a STANDALONE search query,
   using the recent conversation, and
2. write up to two ALTERNATIVE phrasings (synonyms, the
   words a policy document would use).

All queries are searched and the results fused with RRF,
which raises recall. If the LLM fails or returns bad JSON
we simply search with the original question.
=========================================================
"""

import json

import config
import ollama_client


PROMPT = """You turn a user's question into search queries for a document search engine.

Conversation so far (may be empty):
{history}

User question: {question}

Return JSON with:
- "standalone": the question rewritten so it makes sense without the conversation.
  Keep names, numbers and technical terms exactly.
- "alternatives": up to 2 short alternative search queries using different words
  (synonyms, formal wording a document would use).

Return only JSON, for example:
{{"standalone": "annual leave days for employees", "alternatives": ["vacation entitlement per year", "paid time off policy"]}}
"""


def _format_history(history, max_turns=4):
    lines = []
    for turn in (history or [])[-max_turns:]:
        role = turn.get("role", "user")
        content = (turn.get("content") or "").strip().replace("\n", " ")
        if content:
            lines.append(f"{role}: {content[:300]}")
    return "\n".join(lines) or "(none)"


def rewrite_query(question, history=None, max_alternatives=2, generate_fn=None):
    """
    Return {"queries": [...], "rewritten": bool}.
    queries[0] is always the best standalone query.
    """

    generate_fn = generate_fn or ollama_client.generate
    queries = [question]

    try:
        raw = generate_fn(
            PROMPT.format(history=_format_history(history), question=question),
            model=config.REWRITE_MODEL,
            options={"temperature": 0, "num_predict": 160},
            format="json",
        )
        data = json.loads(raw)
    except Exception:
        return {"queries": queries, "rewritten": False}

    standalone = data.get("standalone") if isinstance(data, dict) else None
    alternatives = data.get("alternatives") if isinstance(data, dict) else None

    candidates = []
    if isinstance(standalone, str) and standalone.strip():
        candidates.append(standalone.strip())
    if isinstance(alternatives, list):
        candidates += [a.strip() for a in alternatives if isinstance(a, str) and a.strip()]

    # Always keep the user's own words too (they may contain exact terms).
    seen = set()
    final = []
    for query in candidates[:1] + [question] + candidates[1:1 + max_alternatives]:
        key = query.lower()
        if key not in seen:
            seen.add(key)
            final.append(query[:300])

    return {"queries": final, "rewritten": final != queries}
