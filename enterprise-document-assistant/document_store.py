"""
=========================================================
DOCUMENT STORE (persistent document registry + versions)
=========================================================

Replaces the old in-memory `documents = {}` dictionary, so
documents survive an application restart.

Layout on disk (under config.DOCUMENT_DIR):

    documents/<document_id>/document.json      metadata
    documents/<document_id>/versions/v0000.json original text
    documents/<document_id>/versions/v0001.json after 1st edit
    ...

The ORIGINAL PDF is never modified. Edits made by the agent
are applied to the extracted text and saved as a new version.
Any version can be exported to Markdown or DOCX.
=========================================================
"""

import json
import re
from datetime import datetime, timezone

import config


class DocumentNotFound(Exception):
    pass


class EditError(Exception):
    """Raised when an edit cannot be applied (text not found, ambiguous, ...)."""


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _doc_dir(document_id):
    # document_id comes from URLs, so never let it escape DOCUMENT_DIR.
    if not re.fullmatch(r"[A-Za-z0-9_-]+", document_id or ""):
        raise DocumentNotFound(document_id)
    return config.DOCUMENT_DIR / document_id


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _version_path(document_id, version):
    return _doc_dir(document_id) / "versions" / f"v{version:04d}.json"


# ---------------------------------------------------------
# CREATE / READ
# ---------------------------------------------------------

SOURCE_LABELS = {
    "pdf": "PDF", "docx": "Word document", "txt": "text file", "md": "Markdown file",
    "csv": "CSV file", "html": "HTML file", "web": "web page",
}


def create_document(document_id, filename, file_path, pages,
                    source_type="pdf", unit="page", extra=None):
    """
    Register a new document. `pages` is a list of page texts
    (real pages for PDFs, ~3000-character sections otherwise).
    """

    meta = {
        "document_id": document_id,
        "filename": filename,
        "file_path": str(file_path),
        "source_type": source_type,
        "unit": unit,
        "total_pages": len(pages),
        "current_version": 0,
        "created_at": _now(),
        **(extra or {}),
    }

    _write_json(_version_path(document_id, 0), {
        "version": 0,
        "created_at": meta["created_at"],
        "summary": f"Original text extracted from {SOURCE_LABELS.get(source_type, source_type)}",
        "edits": [],
        "pages": pages,
    })
    _write_json(_doc_dir(document_id) / "document.json", meta)

    return meta


def get_document(document_id):
    """Return document metadata, or raise DocumentNotFound."""

    path = _doc_dir(document_id) / "document.json"

    if not path.exists():
        if not _restore_from_vector_store(document_id):
            raise DocumentNotFound(document_id)

    return _read_json(path)


def delete_document(document_id):
    """Delete a document's text, versions and metadata (not its chunks)."""

    import shutil

    meta = get_document(document_id)
    shutil.rmtree(_doc_dir(document_id), ignore_errors=True)

    file_path = meta.get("file_path")
    if file_path:
        try:
            from pathlib import Path
            path = Path(file_path)
            if path.is_file() and config.UPLOAD_DIR.resolve() in path.resolve().parents:
                path.unlink()
        except OSError:
            pass

    return meta


def list_documents():
    if not config.DOCUMENT_DIR.exists():
        return []

    docs = []
    for path in sorted(config.DOCUMENT_DIR.glob("*/document.json")):
        docs.append(_read_json(path))

    docs.sort(key=lambda d: d["created_at"], reverse=True)
    return docs


def get_pages(document_id, version=None):
    """Return the list of page texts for a version (latest by default)."""

    meta = get_document(document_id)

    if version is None:
        version = meta["current_version"]

    path = _version_path(document_id, version)

    if not path.exists():
        raise DocumentNotFound(f"{document_id} version {version}")

    return _read_json(path)["pages"]


def get_text(document_id, version=None):
    return "\n".join(get_pages(document_id, version))


def list_versions(document_id):
    get_document(document_id)
    versions = []

    for path in sorted((_doc_dir(document_id) / "versions").glob("v*.json")):
        data = _read_json(path)
        versions.append({
            "version": data["version"],
            "created_at": data["created_at"],
            "summary": data["summary"],
            "edits": data["edits"],
        })

    return versions


# ---------------------------------------------------------
# EDITING
# ---------------------------------------------------------

def _find_span(text, old_text):
    """
    Locate `old_text` inside `text`.

    PDF extraction inserts line breaks in odd places, so if an
    exact match fails we retry treating any run of whitespace
    as equivalent. The match must be unique so an edit never
    lands in the wrong place.
    """

    count = text.count(old_text)

    if count == 1:
        start = text.index(old_text)
        return start, start + len(old_text)

    if count > 1:
        raise EditError(
            f"The text appears {count} times on this page. "
            "Include more surrounding words so it is unique."
        )

    words = old_text.split()
    if not words:
        raise EditError("old_text must not be empty.")

    pattern = r"\s+".join(re.escape(word) for word in words)
    matches = list(re.finditer(pattern, text))

    if len(matches) == 1:
        return matches[0].start(), matches[0].end()

    if len(matches) > 1:
        raise EditError(
            f"The text appears {len(matches)} times on this page. "
            "Include more surrounding words so it is unique."
        )

    raise EditError(
        "The text was not found on this page. "
        "Read the page again and copy the exact text to replace."
    )


def apply_edit_to_pages(pages, page_number, old_text, new_text):
    """
    Pure function: return a NEW list of pages with one
    replacement applied. An empty `new_text` deletes the text.
    """

    if not 1 <= page_number <= len(pages):
        raise EditError(
            f"Page {page_number} does not exist. "
            f"The document has {len(pages)} pages."
        )

    text = pages[page_number - 1]
    start, end = _find_span(text, old_text)

    updated = list(pages)
    updated[page_number - 1] = text[:start] + new_text + text[end:]
    return updated


def save_new_version(document_id, pages, summary, edits):
    """Persist `pages` as the next version and make it current."""

    meta = get_document(document_id)
    version = meta["current_version"] + 1

    _write_json(_version_path(document_id, version), {
        "version": version,
        "created_at": _now(),
        "summary": summary,
        "edits": edits,
        "pages": pages,
    })

    meta["current_version"] = version
    meta["updated_at"] = _now()
    _write_json(_doc_dir(document_id) / "document.json", meta)

    return version


# ---------------------------------------------------------
# LEGACY DOCUMENTS
# ---------------------------------------------------------

def _restore_from_vector_store(document_id):
    """
    Documents uploaded before this store existed only live in
    ChromaDB. Their chunking was deterministic (fixed size +
    overlap per page), so the page text can be rebuilt exactly
    from the stored chunks. Returns True if the document was
    restored. Newer (structure-aware) chunks always have a
    document.json, so they are never restored this way.
    """

    from vector_store import get_collection

    try:
        _doc_dir(document_id)
        result = get_collection().get(
            where={"document_id": document_id},
            include=["documents", "metadatas"],
        )
    except Exception:
        return False

    if not result["ids"]:
        return False

    metadatas = result["metadatas"]
    if any(m.get("chunker") for m in metadatas):
        return False

    total_pages = max(m.get("total_pages", m["page_number"]) for m in metadatas)
    filename = metadatas[0].get("filename", f"{document_id}.pdf")

    by_page = {}
    for chunk, meta in zip(result["documents"], metadatas):
        by_page.setdefault(meta["page_number"], []).append(
            (meta["chunk_index"], chunk)
        )

    pages = []
    for page_number in range(1, total_pages + 1):
        chunks = [c for _, c in sorted(by_page.get(page_number, []))]
        if not chunks:
            pages.append("")
            continue
        text = chunks[0] + "".join(c[config.LEGACY_CHUNK_OVERLAP:] for c in chunks[1:])
        pages.append(text)

    create_document(
        document_id,
        filename,
        config.UPLOAD_DIR / f"{document_id}.pdf",
        pages,
    )
    return True
