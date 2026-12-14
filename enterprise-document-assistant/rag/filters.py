"""
=========================================================
METADATA FILTERS
=========================================================

Every chunk is stored with metadata, so a search can be
narrowed before ranking:

    document_ids   only these documents (multi-document search)
    source_types   pdf, docx, txt, md, csv, html, web
    page_from/to   a page (or section) range
    section        text that must appear in the section heading

The same filter is turned into a ChromaDB `where` clause
(for vector search) and a Python check (for BM25).
=========================================================
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class SearchFilters:
    document_ids: List[str] = field(default_factory=list)
    source_types: List[str] = field(default_factory=list)
    page_from: Optional[int] = None
    page_to: Optional[int] = None
    section: Optional[str] = None

    @classmethod
    def for_document(cls, document_id):
        return cls(document_ids=[document_id])

    def to_where(self):
        """ChromaDB where clause (section is checked in Python afterwards)."""

        conditions = []

        if len(self.document_ids) == 1:
            conditions.append({"document_id": self.document_ids[0]})
        elif self.document_ids:
            conditions.append({"document_id": {"$in": list(self.document_ids)}})

        if len(self.source_types) == 1:
            conditions.append({"source_type": self.source_types[0]})
        elif self.source_types:
            conditions.append({"source_type": {"$in": list(self.source_types)}})

        if self.page_from is not None:
            conditions.append({"page_number": {"$gte": int(self.page_from)}})
        if self.page_to is not None:
            conditions.append({"page_number": {"$lte": int(self.page_to)}})

        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    def matches(self, metadata):
        """Python version of the same filter (used by BM25)."""

        if self.document_ids and metadata.get("document_id") not in self.document_ids:
            return False
        # Chunks indexed before v4 have no source_type: they are PDFs.
        if self.source_types and metadata.get("source_type", "pdf") not in self.source_types:
            return False
        page = metadata.get("page_number", 0)
        if self.page_from is not None and page < int(self.page_from):
            return False
        if self.page_to is not None and page > int(self.page_to):
            return False
        return self.section_matches(metadata)

    def section_matches(self, metadata):
        if not self.section:
            return True
        return self.section.lower() in (metadata.get("section") or "").lower()

    def describe(self):
        parts = []
        if self.document_ids:
            parts.append(f"{len(self.document_ids)} document(s)")
        if self.source_types:
            parts.append("type " + "/".join(self.source_types))
        if self.page_from is not None or self.page_to is not None:
            parts.append(f"pages {self.page_from or 1}-{self.page_to or 'end'}")
        if self.section:
            parts.append(f"section ~ '{self.section}'")
        return ", ".join(parts) or "all documents"
