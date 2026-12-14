"""RAG ingestion: chunks keep their source and section for citations."""

from app import config
from app.rag import format_context, load_and_split


def test_chunks_have_source_and_section():
    chunks = load_and_split()
    assert len(chunks) > 10
    for c in chunks:
        assert c.metadata["source"].endswith(".md")
        assert len(c.page_content) <= config.CHUNK_SIZE
    sections = {c.metadata.get("section") for c in chunks}
    assert "Outage compensation" in sections


def test_context_is_numbered_for_citations():
    chunks = load_and_split()[:2]
    text = format_context(chunks)
    assert text.startswith("[1] (source: ")
    assert "\n\n[2] (source: " in text
