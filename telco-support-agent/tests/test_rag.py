"""RAG ingestion: chunks keep their source and section for citations."""

from app import config
from app.rag import format_context, load_and_split


def test_chunks_have_source_and_section():
    chunks = load_and_split()
    assert len(chunks) > 10
    for c in chunks:
        assert c.metadata["source"].endswith(".md")
        assert len(c.page_content) <= config.CHUNK_SIZE + 120     # + header line
    sections = {c.metadata.get("section") for c in chunks}
    assert "Outage compensation" in sections


def test_chunks_start_with_their_heading():
    # Regression test: "What plans do you offer?" failed because the plan list
    # chunk had lost its "Postpaid plans" heading.
    plan_chunk = next(c for c in load_and_split() if "Basic 299" in c.page_content)
    assert plan_chunk.page_content.startswith(
        "TelcoOne Postpaid Plans and International Roaming > Postpaid plans\n")


def test_context_is_numbered_for_citations():
    chunks = load_and_split()[:2]
    text = format_context(chunks)
    assert text.startswith("[1] (source: ")
    assert "\n\n[2] (source: " in text
