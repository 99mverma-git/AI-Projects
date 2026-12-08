"""
=========================================================
CITATIONS
=========================================================

Grounded answers need verifiable sources. Retrieved chunks
are numbered [1], [2], ... in the prompt, the model is told
to cite those numbers, and we return a citation list that
maps each number to the file, page, section and the exact
passage. Citations the model actually used are flagged.
=========================================================
"""

import re


UNIT_LABELS = {"page": "page", "section": "section"}


def location(metadata):
    unit = metadata.get("unit", "page")
    return f"{UNIT_LABELS.get(unit, unit)} {metadata.get('page_number')}"


def build_citations(results, snippet_chars=320):
    citations = []
    for number, result in enumerate(results, start=1):
        meta = result["metadata"]
        text = result["text"].strip()
        citations.append({
            "id": number,
            "document_id": meta.get("document_id"),
            "filename": meta.get("filename"),
            "page_number": meta.get("page_number"),
            "unit": meta.get("unit", "page"),
            "section": meta.get("section") or "",
            "source_type": meta.get("source_type", "pdf"),
            "chunk_index": meta.get("chunk_index"),
            "snippet": text if len(text) <= snippet_chars else text[:snippet_chars] + "...",
            "scores": result.get("scores", {}),
        })
    return citations


def build_context(results):
    """Numbered context block for the prompt."""

    blocks = []
    for number, result in enumerate(results, start=1):
        meta = result["metadata"]
        header = f"[{number}] {meta.get('filename')}, {location(meta)}"
        if meta.get("section"):
            header += f", section: {meta['section']}"
        blocks.append(f"{header}\n{result['text'].strip()}")
    return "\n\n---\n\n".join(blocks)


def cited_numbers(answer, max_number):
    """Which [n] markers appear in the answer ("[1]", "[1, 3]", "[2][3]")."""

    found = set()
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer or ""):
        for number in group.split(","):
            value = int(number)
            if 1 <= value <= max_number:
                found.add(value)
    return sorted(found)


def mark_used(citations, answer):
    used = set(cited_numbers(answer, len(citations)))
    for citation in citations:
        citation["cited"] = citation["id"] in used
    return citations
