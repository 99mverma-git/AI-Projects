from rag.chunker import chunk_document, contextual_text, heading_level, iter_blocks


def test_heading_detection():
    assert heading_level("# Leave policy") == 1
    assert heading_level("### Details") == 3
    assert heading_level("EMPLOYEE BENEFITS") == 1
    assert heading_level("2.1 Remote Work") == 2
    assert heading_level("Employee Handbook") == 2
    assert heading_level("All employees receive 20 days of annual leave per year.") == 0
    assert heading_level("Leave requests must be approved by a manager") == 0
    assert heading_level("- a bullet point") == 0


def test_bullets_start_new_paragraphs():
    blocks = list(iter_blocks("Intro line\n- first item\n- second item"))
    assert [b[2] for b in blocks] == ["Intro line", "- first item", "- second item"]


def test_sections_are_tracked_across_pages():
    pages = [
        "# Handbook\n\n## Leave\nEmployees get 20 days.",
        "More about leave on page two.\n\n## Benefits\nMedical insurance.",
    ]
    chunks = chunk_document(pages, chunk_size=200, chunk_overlap=20)
    by_text = {c["text"]: c for c in chunks}

    leave = next(c for c in chunks if "20 days" in c["text"])
    assert leave["section"] == "Handbook > Leave"
    assert "## Leave" in leave["text"]  # heading kept with its body

    page_two = next(c for c in chunks if "page two" in c["text"])
    assert page_two["page_number"] == 2 and page_two["section"] == "Handbook > Leave"

    benefits = next(c for c in chunks if "Medical" in c["text"])
    assert benefits["section"] == "Handbook > Benefits"
    assert [c["chunk_index"] for c in chunks if c["page_number"] == 2] == [0, 1]
    assert by_text


def test_chunks_respect_size_and_sentence_boundaries():
    sentences = [f"Sentence number {i} talks about topic {i}." for i in range(60)]
    chunks = chunk_document([" ".join(sentences)], chunk_size=300, chunk_overlap=80)

    assert len(chunks) > 5
    for chunk in chunks:
        assert len(chunk["text"]) <= 300
        assert chunk["text"].startswith("Sentence number")
        assert chunk["text"].endswith(".")

    # Overlap: each chunk starts with the last sentence of the previous one.
    for previous, current in zip(chunks, chunks[1:]):
        assert current["text"].split("\n")[0] in previous["text"]


def test_text_without_punctuation_is_split_by_words():
    words = " ".join(f"word{i}" for i in range(500))
    chunks = chunk_document([words], chunk_size=200, chunk_overlap=0)
    assert all(len(c["text"]) <= 200 for c in chunks)
    rebuilt = " ".join(" ".join(c["text"].split()) for c in chunks)
    assert rebuilt == words  # nothing lost, no word cut in half


def test_empty_pages_and_bad_settings():
    assert chunk_document(["", "  \n "]) == []
    for size, overlap in [(0, 0), (100, 100), (100, -1)]:
        try:
            chunk_document(["x"], size, overlap)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_contextual_header():
    chunk = {"text": "Body", "section": "Benefits"}
    assert contextual_text(chunk, "hr.pdf") == "hr.pdf | Benefits\nBody"
    assert contextual_text({"text": "Body", "section": ""}) == "Body"
