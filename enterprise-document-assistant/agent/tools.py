"""
Tools the agent can call.

Each tool has:
- a JSON schema (sent to Ollama so the model knows how to call it)
- a Python implementation that receives the chat session

Tool results are returned to the model as JSON strings. Errors
are returned as {"error": "..."} instead of raising, so the
model can read the problem and try again (self-correction).
"""

import json

import document_store
from rag import retriever
from rag.citations import location
from rag.filters import SearchFilters

from . import edits


MAX_READ_CHARS = 8000


def _schema(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


TOOL_SCHEMAS = [
    _schema(
        "get_document_info",
        "Get the document's filename, number of pages, current version "
        "and any edits waiting for the user's confirmation.",
        {},
        [],
    ),
    _schema(
        "search_document",
        "Hybrid search (meaning + exact keywords) over the document. "
        "Returns the most relevant passages with their page numbers and "
        "section headings. Use this to answer questions and to find text "
        "before editing it.",
        {
            "query": {"type": "string", "description": "What to look for. Use the words the document would use."},
            "top_k": {"type": "integer", "description": "Number of passages (1-8). Default 4."},
            "page_from": {"type": "integer", "description": "Optional: only search from this page."},
            "page_to": {"type": "integer", "description": "Optional: only search up to this page."},
            "section": {"type": "string", "description": "Optional: only passages whose section heading contains this text."},
        },
        ["query"],
    ),
    _schema(
        "read_pages",
        "Read the full current text of a range of pages. Use it for "
        "summaries, for questions that need a whole section, and to copy "
        "the exact text before proposing an edit.",
        {
            "start_page": {"type": "integer", "description": "First page (1-based)."},
            "end_page": {"type": "integer", "description": "Last page (inclusive). Defaults to start_page."},
        },
        ["start_page"],
    ),
    _schema(
        "propose_edit",
        "Propose replacing text on one page. old_text must be copied "
        "exactly from the page (read it first). Use an empty new_text to "
        "delete. To insert, include nearby text in old_text and repeat it "
        "in new_text with the addition. The edit is NOT applied until "
        "apply_edits is called.",
        {
            "page_number": {"type": "integer", "description": "Page containing the text."},
            "old_text": {"type": "string", "description": "Exact text currently on the page."},
            "new_text": {"type": "string", "description": "Replacement text."},
            "reason": {"type": "string", "description": "Short description of the change."},
        },
        ["page_number", "old_text", "new_text"],
    ),
    _schema(
        "apply_edits",
        "Apply pending edits and save a new version of the document. "
        "Only call this after the user has confirmed the proposed edits.",
        {
            "edit_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Ids of pending edits to apply, e.g. [\"e1\"]. Omit to apply all.",
            },
        },
        [],
    ),
    _schema(
        "discard_edits",
        "Discard pending edits the user does not want.",
        {
            "edit_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Ids of pending edits to discard. Omit to discard all.",
            },
        },
        [],
    ),
]


# Only offered when the user turns on "search all documents".
LIBRARY_SCHEMA = _schema(
    "search_library",
    "Search ALL documents in the library, not just the current one. "
    "Use it when the user asks to compare documents or the answer may "
    "be in another document. Results include the filename.",
    {
        "query": {"type": "string", "description": "What to look for."},
        "top_k": {"type": "integer", "description": "Number of passages (1-8). Default 5."},
    },
    ["query"],
)


def tool_schemas(library_search=False):
    return TOOL_SCHEMAS + ([LIBRARY_SCHEMA] if library_search else [])


# ---------------------------------------------------------
# Argument helpers (small models sometimes send "2" for 2)
# ---------------------------------------------------------

def _int(value, name, default=None):
    if value is None or value == "":
        if default is None:
            raise ValueError(f"'{name}' is required")
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(f"'{name}' must be a whole number, got {value!r}")


def _id_list(value):
    if value is None or value == "" or value == []:
        return None
    if isinstance(value, str):
        value = [v.strip() for v in value.replace("[", "").replace("]", "")
                 .replace('"', "").split(",") if v.strip()]
    return [str(v) for v in value]


# ---------------------------------------------------------
# Implementations
# ---------------------------------------------------------

class ToolBox:
    """Executes tool calls for one chat session and records sources."""

    def __init__(self, session, library_search=False):
        self.session = session
        self.library_search = library_search
        self.document_id = session["document_id"]
        self.sources = []
        self.applied = []

    def run(self, name, arguments):
        handler = getattr(self, f"tool_{name}", None)

        if handler is None or (name == "search_library" and not self.library_search):
            result = {"error": f"Unknown tool '{name}'."}
        else:
            try:
                result = handler(**(arguments or {}))
            except TypeError as error:
                result = {"error": f"Invalid arguments for {name}: {error}"}
            except (ValueError, document_store.EditError) as error:
                result = {"error": str(error)}

        return result

    def tool_get_document_info(self):
        meta = document_store.get_document(self.document_id)
        return {
            "filename": meta["filename"],
            "total_pages": meta["total_pages"],
            "current_version": meta["current_version"],
            "pending_edits": list(self.session["pending_edits"].values()),
        }

    def _search(self, query, top_k, filters, current_only):
        found = retriever.search(str(query), filters=filters, top_k=top_k)

        results = []
        for result in found["results"]:
            meta = result["metadata"]
            source = {
                "document_id": meta["document_id"],
                "filename": meta.get("filename"),
                "page_number": meta["page_number"],
                "unit": meta.get("unit", "page"),
                "section": meta.get("section", ""),
                "chunk_index": meta["chunk_index"],
            }
            self.sources.append({"type": "search", **source, "scores": result["scores"]})
            item = {
                "page_number": meta["page_number"],
                "section": meta.get("section", ""),
                "text": result["text"],
            }
            if not current_only:
                item = {"filename": meta.get("filename"), "location": location(meta), **item}
            results.append(item)

        if not results:
            return {"results": [], "note": "No matching passages found. Try other words."}
        return {"results": results}

    def tool_search_document(self, query, top_k=4, page_from=None, page_to=None, section=None):
        top_k = max(1, min(_int(top_k, "top_k", 4), 8))
        filters = SearchFilters(
            document_ids=[self.document_id],
            page_from=_int(page_from, "page_from") if page_from not in (None, "") else None,
            page_to=_int(page_to, "page_to") if page_to not in (None, "") else None,
            section=str(section).strip() or None if section else None,
        )
        return self._search(query, top_k, filters, current_only=True)

    def tool_search_library(self, query, top_k=5):
        top_k = max(1, min(_int(top_k, "top_k", 5), 8))
        return self._search(query, top_k, SearchFilters(), current_only=False)

    def tool_read_pages(self, start_page, end_page=None):
        pages = document_store.get_pages(self.document_id)
        start = _int(start_page, "start_page")
        end = _int(end_page, "end_page", start)

        if not 1 <= start <= len(pages):
            return {"error": f"Page {start} does not exist. The document has {len(pages)} pages."}

        end = max(start, min(end, len(pages)))
        output, used = [], 0

        for number in range(start, end + 1):
            text = pages[number - 1]
            if used + len(text) > MAX_READ_CHARS and output:
                return {
                    "pages": output,
                    "note": f"Stopped before page {number} to keep the response short. "
                            f"Call read_pages again starting at page {number}.",
                }
            output.append({"page_number": number, "text": text})
            used += len(text)
            self.sources.append({
                "type": "read",
                "document_id": self.document_id,
                "page_number": number,
            })

        return {"pages": output}

    def tool_propose_edit(self, page_number, old_text, new_text, reason=""):
        edit = edits.propose_edit(
            self.session,
            _int(page_number, "page_number"),
            old_text,
            new_text or "",
            reason or "",
        )
        return {
            "status": "pending",
            "edit": edit,
            "note": "Show this edit to the user and ask them to confirm before applying.",
        }

    def tool_apply_edits(self, edit_ids=None):
        result = edits.apply_edits(self.session, _id_list(edit_ids))
        if result["applied"]:
            self.applied.append(result)
        return result

    def tool_discard_edits(self, edit_ids=None):
        discarded = edits.discard_edits(self.session, _id_list(edit_ids))
        return {"discarded": [e["edit_id"] for e in discarded]}


def to_message_content(result):
    return json.dumps(result, ensure_ascii=False)
