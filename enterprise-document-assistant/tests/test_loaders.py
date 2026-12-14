import io

import docx
import pytest

from rag import loaders
from rag.loaders import LoaderError, load_bytes, paginate


def make_docx():
    document = docx.Document()
    document.add_heading("Travel Policy", level=1)
    document.add_paragraph("Flights over six hours may be booked in business class.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "City", "Daily limit"
    table.cell(1, 0).text, table.cell(1, 1).text = "London", "250 GBP"
    document.add_paragraph("Receipts are required for every expense.")
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_docx_keeps_headings_and_tables_in_order():
    loaded = load_bytes("travel.docx", make_docx())
    text = loaded.pages[0]
    assert loaded.source_type == "docx" and loaded.unit == "section"
    assert text.startswith("## Travel Policy")
    assert "City | Daily limit\nLondon | 250 GBP" in text
    assert text.index("business class") < text.index("London") < text.index("Receipts")


def test_csv_rows_become_labelled_lines():
    data = b"name,department,laptop\nAsha,Engineering,XJ-9\nBen,Sales,\n"
    loaded = load_bytes("staff.csv", data)
    text = loaded.pages[0]
    assert "Columns: name, department, laptop" in text
    assert "Row 1: name: Asha; department: Engineering; laptop: XJ-9" in text
    assert "Row 2: name: Ben; department: Sales" in text
    assert loaded.info["rows"] == 2


def test_text_and_markdown():
    loaded = load_bytes("notes.md", "# Title\n\nFirst paragraph.\n\nSecond.".encode())
    assert loaded.source_type == "md"
    assert loaded.pages == ["# Title\n\nFirst paragraph.\n\nSecond."]
    assert load_bytes("x.txt", "héllo".encode("cp1252")).pages == ["héllo"]


def test_html_reader_mode():
    html = b"""<html><head><title>Leave Policy</title><style>p{}</style></head>
    <body><nav>Home | About</nav><h1>Leave</h1><p>Staff get <b>20 days</b>.</p>
    <ul><li>Carry over 5 days</li></ul><script>alert(1)</script>
    <table><tr><td>A</td><td>B</td></tr></table><footer>(c) 2026</footer></body></html>"""
    loaded = load_bytes("page.html", html)
    text = loaded.pages[0]
    assert loaded.title == "Leave Policy"
    assert "# Leave" in text and "Staff get 20 days." in text and "- Carry over 5 days" in text
    assert "A | B" in text
    for junk in ("Home", "alert", "(c) 2026", "p{}"):
        assert junk not in text


def test_paginate_splits_at_block_boundaries():
    blocks = [f"Paragraph {i} " + "x" * 90 for i in range(10)] + ["# Next", "tail"]
    pages = paginate(blocks, page_chars=300)
    assert len(pages) > 3
    assert all(p.startswith("Paragraph") or p.startswith("# Next") for p in pages)
    assert "\n\n".join(pages).count("Paragraph") == 10


def test_pdf(pdf_bytes):
    loaded = load_bytes("handbook.pdf", pdf_bytes)
    assert len(loaded.pages) == 2 and "annual leave" in loaded.pages[0]
    assert loaded.info["ocr_pages"] == []


@pytest.mark.parametrize("name, data, message", [
    ("virus.exe", b"MZ", "Unsupported"),
    ("empty.txt", b"", "empty"),
    ("blank.txt", b"   \n\n ", "No extractable text"),
    ("broken.pdf", b"not a pdf", "Could not open PDF"),
])
def test_bad_files(name, data, message):
    with pytest.raises(LoaderError, match=message):
        load_bytes(name, data)


class FakeResponse:
    def __init__(self, content, content_type):
        self.content = content
        self.headers = {"content-type": content_type}

    def raise_for_status(self):
        pass


def test_load_url(monkeypatch):
    monkeypatch.setattr(loaders.requests, "get", lambda url, **kw: FakeResponse(
        b"<title>Remote Work</title><h2>Rules</h2><p>Two days a week.</p>", "text/html"
    ))
    loaded = loaders.load_url("https://intranet.example.com/remote")
    assert loaded.source_type == "web" and loaded.info["url"].endswith("/remote")
    assert "Two days a week." in loaded.pages[0]
    assert loaders.filename_for_url("https://x.com/a/b", loaded.title) == "Remote Work"
    assert loaders.filename_for_url("https://x.com/a/b") == "x.com/b"

    with pytest.raises(LoaderError, match="http"):
        loaders.load_url("file:///etc/passwd")
