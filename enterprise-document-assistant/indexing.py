"""
RAG indexing: pages -> structure-aware chunks -> embeddings -> ChromaDB.

Chunks are created page by page so each chunk keeps its page
number, and they also remember their section heading. After the
agent edits a page, only that page is re-indexed (the whole
document is re-chunked in memory so section headings stay
correct, but only the changed pages are embedded again).
"""

import config
import ollama_client
from rag import retriever
from rag.chunker import chunk_document, contextual_text
from vector_store import get_collection


CHUNKER_VERSION = "structured-v1"


def index_pages(document_id, filename, pages, page_numbers=None, version=0,
                source_type="pdf", unit="page"):
    """
    (Re-)index the given 1-based page numbers (all pages by default).
    Returns the number of chunks stored.
    """

    collection = get_collection()
    total_pages = len(pages)

    if page_numbers is None:
        page_numbers = range(1, total_pages + 1)

    page_numbers = sorted(set(page_numbers))
    wanted = set(page_numbers)

    chunks = [
        chunk for chunk in chunk_document(
            pages,
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
        )
        if chunk["page_number"] in wanted
    ]

    ids = [f"{document_id}_p{c['page_number']}_c{c['chunk_index']}" for c in chunks]
    metadatas = [
        {
            "document_id": document_id,
            "filename": filename,
            "chunk_index": c["chunk_index"],
            "page_number": c["page_number"],
            "total_pages": total_pages,
            "version": version,
            "section": c["section"][:300],
            "source_type": source_type,
            "unit": unit,
            "chunker": CHUNKER_VERSION,
        }
        for c in chunks
    ]

    # Embed first: if Ollama is down we keep the old chunks.
    # The embedded text gets a "filename | section" header for context.
    embeddings = (
        ollama_client.generate_embeddings([contextual_text(c, filename) for c in chunks])
        if chunks else []
    )

    # Remove the old chunks of these pages, then add the new ones.
    for page_number in page_numbers:
        collection.delete(where={
            "$and": [
                {"document_id": document_id},
                {"page_number": page_number},
            ]
        })

    if chunks:
        collection.upsert(
            ids=ids,
            documents=[c["text"] for c in chunks],
            embeddings=embeddings,
            metadatas=metadatas,
        )

    retriever.invalidate()
    return len(chunks)


def delete_document(document_id):
    """Remove every chunk of a document from the vector store."""

    get_collection().delete(where={"document_id": document_id})
    retriever.invalidate()
