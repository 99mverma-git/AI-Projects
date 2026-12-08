"""
Export any version of a document's text to Markdown or DOCX.

The original PDF is never changed; exports are how users get
an edited copy of the document out of the application.
"""

import io
from pathlib import Path

from docx import Document


def _title(filename, version):
    stem = Path(filename).stem
    return f"{stem} (version {version})" if version else stem


def to_markdown(filename, pages, version=0):
    lines = [f"# {_title(filename, version)}", ""]

    for number, text in enumerate(pages, start=1):
        lines.append(f"## Page {number}")
        lines.append("")
        lines.append(text.strip())
        lines.append("")

    return "\n".join(lines)


def to_docx(filename, pages, version=0):
    document = Document()
    document.add_heading(_title(filename, version), level=0)

    for number, text in enumerate(pages, start=1):
        document.add_heading(f"Page {number}", level=1)

        # Blank lines separate paragraphs; single line breaks
        # from PDF extraction are joined back into sentences.
        for block in text.strip().split("\n\n"):
            paragraph = " ".join(line.strip() for line in block.splitlines())
            if paragraph:
                document.add_paragraph(paragraph)

    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()
