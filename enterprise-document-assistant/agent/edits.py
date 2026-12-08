"""
Edit workflow: PROPOSE -> (user confirms) -> APPLY.

The agent never changes a document silently. It first
proposes an edit, which is validated against the current
text and stored as "pending" in the chat session. Applying
pending edits creates a new document version and re-indexes
the changed pages so RAG search sees the new text.
"""

import document_store
from indexing import index_pages


def propose_edit(session, page_number, old_text, new_text, reason=""):
    document_id = session["document_id"]
    pages = document_store.get_pages(document_id)

    # Dry run: raises EditError if the text cannot be located.
    document_store.apply_edit_to_pages(pages, page_number, old_text, new_text)

    edit_id = f"e{session['next_edit_number']}"
    session["next_edit_number"] += 1

    edit = {
        "edit_id": edit_id,
        "page_number": page_number,
        "old_text": old_text,
        "new_text": new_text,
        "reason": reason,
    }
    session["pending_edits"][edit_id] = edit
    return edit


def apply_edits(session, edit_ids=None):
    """
    Apply pending edits (all of them if edit_ids is None) as ONE
    new version. Returns {"version", "applied", "failed"}.
    """

    document_id = session["document_id"]
    meta = document_store.get_document(document_id)
    pending = session["pending_edits"]

    if edit_ids is None:
        edit_ids = list(pending)

    unknown = [e for e in edit_ids if e not in pending]
    if unknown:
        raise document_store.EditError(
            f"Unknown or already applied edit ids: {', '.join(unknown)}. "
            f"Pending edits: {', '.join(pending) or 'none'}."
        )

    pages = document_store.get_pages(document_id)
    applied, failed, changed_pages = [], [], set()

    for edit_id in edit_ids:
        edit = pending[edit_id]
        try:
            pages = document_store.apply_edit_to_pages(
                pages, edit["page_number"], edit["old_text"], edit["new_text"]
            )
            applied.append(edit)
            changed_pages.add(edit["page_number"])
        except document_store.EditError as error:
            failed.append({"edit_id": edit_id, "error": str(error)})

    if not applied:
        return {"version": meta["current_version"], "applied": [], "failed": failed}

    summary = "; ".join(
        e["reason"] or f"Edit on page {e['page_number']}" for e in applied
    )
    version = document_store.save_new_version(document_id, pages, summary, applied)

    for edit in applied:
        pending.pop(edit["edit_id"], None)

    # Keep the vector index in sync with the latest text.
    # The new version is already saved, so a failure here only
    # means search may show old text until the page is re-indexed.
    try:
        index_pages(
            document_id, meta["filename"], pages,
            page_numbers=changed_pages, version=version,
            source_type=meta.get("source_type", "pdf"),
            unit=meta.get("unit", "page"),
        )
        reindexed = True
    except Exception as error:
        print("Re-indexing failed after edit:", error)
        reindexed = False

    return {
        "version": version,
        "applied": applied,
        "failed": failed,
        "reindexed": reindexed,
    }


def discard_edits(session, edit_ids=None):
    pending = session["pending_edits"]
    if edit_ids is None:
        edit_ids = list(pending)
    return [pending.pop(e) for e in edit_ids if e in pending]
