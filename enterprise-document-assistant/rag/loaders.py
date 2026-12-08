"""
=========================================================
MULTI-FORMAT INGESTION
=========================================================

Every loader turns a source into a list of "pages" (plain
text). The rest of the app (versions, edits, citations,
re-indexing) works on pages, so supporting a new format only
means writing one function here.

    PDF   real pages (PyMuPDF). Pages with no text layer
          (scans) are OCR'd with Tesseract when available.
    DOCX  headings become Markdown "#" lines and tables become
          "a | b | c" rows, so the chunker can see structure.
    TXT / MD
    CSV   one "column: value" line per row, header kept.
    HTML / web URL
          readable text only (scripts, menus, footers dropped).

Formats without real pages are split into "sections" of
about config.PAGE_CHARS characters, always at a paragraph
or heading boundary.
=========================================================
"""

import csv
import io
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

import requests

import config


class LoaderError(ValueError):
    """The file is empty, unreadable or of an unsupported type."""


@dataclass
class LoadedDocument:
    pages: list
    source_type: str            # pdf | docx | txt | md | csv | html | web
    unit: str = "page"          # what one "page" is called in citations
    title: str = ""
    info: dict = field(default_factory=dict)


SUPPORTED_EXTENSIONS = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".txt": "txt",
    ".md": "md",
    ".markdown": "md",
    ".csv": "csv",
    ".html": "html",
    ".htm": "html",
}


def source_type_for(filename):
    return SUPPORTED_EXTENSIONS.get(Path(filename or "").suffix.lower())


def load_bytes(filename, data):
    """Load an uploaded file. Raises LoaderError on bad input."""

    source_type = source_type_for(filename)

    if source_type is None:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise LoaderError(f"Unsupported file type. Allowed: {allowed}")

    if not data:
        raise LoaderError("Uploaded file is empty")

    loader = {
        "pdf": load_pdf,
        "docx": load_docx,
        "txt": load_text,
        "md": load_text,
        "csv": load_csv,
        "html": load_html,
    }[source_type]

    loaded = loader(data)
    loaded.source_type = source_type

    if not "".join(loaded.pages).strip():
        raise LoaderError("No extractable text found in the file")

    return loaded


# ---------------------------------------------------------
# PDF (with optional OCR for scanned pages)
# ---------------------------------------------------------

def _ocr_page(page):
    """OCR one page with Tesseract via PyMuPDF. Returns '' if unavailable."""

    try:
        textpage = page.get_textpage_ocr(full=True, dpi=200)
        return page.get_text(textpage=textpage)
    except Exception:
        return ""


def load_pdf(data):
    import pymupdf as fitz

    try:
        document = fitz.open(stream=data, filetype="pdf")
    except Exception as error:
        raise LoaderError(f"Could not open PDF: {error}")

    pages, ocr_pages = [], []

    try:
        for number, page in enumerate(document, start=1):
            text = page.get_text()

            if not text.strip() and config.OCR_ENABLED:
                text = _ocr_page(page)
                if text.strip():
                    ocr_pages.append(number)

            pages.append(text)

        title = (document.metadata or {}).get("title") or ""
    finally:
        document.close()

    return LoadedDocument(pages, "pdf", "page", title, {"ocr_pages": ocr_pages})


# ---------------------------------------------------------
# Formats without pages: split into sections
# ---------------------------------------------------------

def paginate(blocks, page_chars=None):
    """
    Group text blocks into pages of about `page_chars`.
    A heading ("# ...") prefers to start a new page once the
    current one is at least half full, so sections stay together.
    """

    page_chars = page_chars or config.PAGE_CHARS
    pages, current, size = [], [], 0

    for block in blocks:
        block = block.strip()
        if not block:
            continue

        is_heading = block.startswith("#")
        too_big = size + len(block) > page_chars
        heading_break = is_heading and size > page_chars // 2

        if current and (too_big or heading_break):
            pages.append("\n\n".join(current))
            current, size = [], 0

        current.append(block)
        size += len(block) + 2

    if current:
        pages.append("\n\n".join(current))

    return pages


def _decode(data):
    for encoding in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            text = data.decode(encoding)
            if "\x00" not in text:
                return text
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def load_text(data):
    text = _decode(data).replace("\r\n", "\n")
    blocks = re.split(r"\n\s*\n", text)
    return LoadedDocument(paginate(blocks), "txt", "section")


def load_docx(data):
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as error:
        raise LoaderError(f"Could not open DOCX: {error}")

    blocks = []
    body = document.element.body

    # Walk the body in order so tables stay next to their text.
    for child in body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]

        if tag == "p":
            paragraph = Paragraph(child, document)
            text = paragraph.text.strip()
            if not text:
                continue
            style = (paragraph.style.name if paragraph.style is not None else "") or ""
            match = re.match(r"Heading (\d)", style)
            if style == "Title":
                text = f"# {text}"
            elif match:
                text = f"{'#' * min(int(match.group(1)) + 1, 6)} {text}"
            elif style.startswith("List"):
                text = f"- {text}"
            blocks.append(text)

        elif tag == "tbl":
            rows = []
            for row in Table(child, document).rows:
                cells = [cell.text.strip() for cell in row.cells]
                rows.append(" | ".join(cells))
            if rows:
                blocks.append("\n".join(rows))

    title = document.core_properties.title or ""
    return LoadedDocument(paginate(blocks), "docx", "section", title)


def load_csv(data, rows_per_block=1):
    text = _decode(data)

    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel

    reader = csv.reader(io.StringIO(text), dialect)
    rows = [row for row in reader if any(cell.strip() for cell in row)]

    if not rows:
        raise LoaderError("The CSV file has no rows")

    header = [h.strip() or f"column_{i + 1}" for i, h in enumerate(rows[0])]
    blocks = [f"Columns: {', '.join(header)}"]

    for number, row in enumerate(rows[1:], start=1):
        pairs = [
            f"{header[i] if i < len(header) else f'column_{i + 1}'}: {value.strip()}"
            for i, value in enumerate(row) if value.strip()
        ]
        blocks.append(f"Row {number}: " + "; ".join(pairs))

    return LoadedDocument(paginate(blocks), "csv", "section", info={"rows": len(rows) - 1})


# ---------------------------------------------------------
# HTML and web pages
# ---------------------------------------------------------

class _ReadableText(HTMLParser):
    """Very small 'reader mode': keeps headings, paragraphs, lists."""

    SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header",
            "form", "aside", "button", "iframe", "template"}
    BLOCK = {"p", "div", "section", "article", "main", "br", "tr", "table",
             "ul", "ol", "blockquote", "pre", "figure", "dd", "dt"}
    HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks, self.current = [], []
        self.skip_depth = 0
        self.title, self.in_title = "", False
        self.prefix = ""

    def _flush(self):
        text = re.sub(r"\s+", " ", "".join(self.current)).strip()
        if text:
            self.blocks.append(self.prefix + text)
        self.current, self.prefix = [], ""

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip_depth += 1
        elif tag == "title":
            self.in_title = True
        elif tag in self.HEADINGS:
            self._flush()
            self.prefix = "#" * self.HEADINGS[tag] + " "
        elif tag == "li":
            self._flush()
            self.prefix = "- "
        elif tag in ("td", "th"):
            self.current.append(" | ")
        elif tag in self.BLOCK:
            self._flush()

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip_depth = max(0, self.skip_depth - 1)
        elif tag == "title":
            self.in_title = False
        elif tag in self.HEADINGS or tag == "li" or tag in self.BLOCK:
            self._flush()

    def handle_data(self, data):
        if self.in_title:
            self.title += data
        elif not self.skip_depth:
            self.current.append(data)

    def close(self):
        super().close()
        self._flush()


def html_to_blocks(html):
    parser = _ReadableText()
    parser.feed(html)
    parser.close()
    blocks = [b.replace("|  |", "|").strip(" |") for b in parser.blocks]
    return [b for b in blocks if b], parser.title.strip()


def load_html(data):
    blocks, title = html_to_blocks(_decode(data))
    return LoadedDocument(paginate(blocks), "html", "section", title)


def load_url(url, timeout=20):
    """Download a web page (or a PDF / text file at a URL) and load it."""

    parsed = urlparse(url or "")
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise LoaderError("Enter a full web address starting with http:// or https://")

    try:
        response = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": "EnterpriseDocumentAssistant/4.0"},
        )
        response.raise_for_status()
    except requests.exceptions.RequestException as error:
        raise LoaderError(f"Could not download the page: {error}")

    data = response.content
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise LoaderError(f"The page is larger than {config.MAX_UPLOAD_MB} MB")

    content_type = response.headers.get("content-type", "").lower()
    path_type = source_type_for(parsed.path)

    if "pdf" in content_type or path_type == "pdf":
        loaded = load_pdf(data)
    elif "csv" in content_type or path_type == "csv":
        loaded = load_csv(data)
    elif "text/plain" in content_type or path_type in ("txt", "md"):
        loaded = load_text(data)
    else:
        loaded = load_html(data)

    loaded.info["url"] = url
    loaded.info["format"] = loaded.source_type
    loaded.source_type = "web"

    if not "".join(loaded.pages).strip():
        raise LoaderError("No readable text found on that page")

    return loaded


def filename_for_url(url, title=""):
    """A friendly display name for a web page."""

    if title:
        name = re.sub(r"[^\w\s.-]", "", title).strip()[:80]
        if name:
            return name
    parsed = urlparse(url)
    tail = parsed.path.rstrip("/").rsplit("/", 1)[-1]
    return f"{parsed.netloc}{'/' + tail if tail else ''}"
