import pytest

import config
import document_store
from document_store import EditError, apply_edit_to_pages
from chunking import split_text
from tests.conftest import PAGES, fake_embedding
from vector_store import get_collection


def test_exact_replacement():
    pages = apply_edit_to_pages(PAGES, 1, "20 days", "25 days")
    assert "25 days of annual leave" in pages[0]
    assert PAGES[0].count("20 days") == 1  # input not mutated


def test_whitespace_tolerant_match():
    pages = ["Leave requests must\nbe approved by a\n manager."]
    out = apply_edit_to_pages(pages, 1, "must be approved by a manager", "need HR approval")
    assert out[0] == "Leave requests need HR approval."


@pytest.mark.parametrize("page, old, message", [
    (3, "x", "does not exist"),
    (1, "nonexistent phrase", "not found"),
    (1, "e", "appears"),
])
def test_edit_errors(page, old, message):
    with pytest.raises(EditError, match=message):
        apply_edit_to_pages(PAGES, page, old, "y")


def test_versions_persist(indexed_document):
    pages = apply_edit_to_pages(PAGES, 2, "two days", "three days")
    version = document_store.save_new_version(indexed_document, pages, "remote", [])

    assert version == 1
    assert "three days" in document_store.get_text(indexed_document)
    assert "two days" in document_store.get_text(indexed_document, version=0)
    assert [v["version"] for v in document_store.list_versions(indexed_document)] == [0, 1]


def test_unknown_and_unsafe_ids():
    for bad in ["missing", "../etc", ""]:
        with pytest.raises(document_store.DocumentNotFound):
            document_store.get_document(bad)


def test_legacy_document_restored_from_chroma():
    """Documents indexed before the store existed are rebuilt from their chunks."""

    long_page = " ".join(f"word{i}" for i in range(400))  # spans several chunks
    pages = [long_page, "", "short last page"]

    # Store chunks exactly like the old (pre-v4) fixed-size indexer did.
    ids, docs, metas = [], [], []
    for number, page in enumerate(pages, start=1):
        for i, chunk in enumerate(split_text(page, 500, 100)):
            ids.append(f"legacy-doc_p{number}_c{i}")
            docs.append(chunk)
            metas.append({"document_id": "legacy-doc", "filename": "old.pdf",
                          "chunk_index": i, "page_number": number, "total_pages": 3})
    get_collection().upsert(ids=ids, documents=docs, metadatas=metas,
                            embeddings=[fake_embedding(d) for d in docs])

    meta = document_store.get_document("legacy-doc")

    assert meta["filename"] == "old.pdf"
    assert meta["total_pages"] == 3
    assert document_store.get_pages("legacy-doc") == pages
    assert (config.DOCUMENT_DIR / "legacy-doc" / "document.json").exists()
