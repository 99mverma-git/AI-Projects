"""
RAG indexing: page text -> chunks -> embeddings -> ChromaDB.

Chunks are created page by page so each chunk keeps its page
number. After the agent edits a page, only that page is
re-indexed, so search results always reflect the latest
version of the document.
"""

from chunking import split_text
import ollama_client
from vector_store import get_collection

import config


def index_pages(document_id, filename, pages, page_numbers=None, version=0):
    """
    (Re-)index the given 1-based page numbers (all pages by default).
    Returns the number of chunks stored.
    """

    collection = get_collection()
    total_pages = len(pages)

    if page_numbers is None:
        page_numbers = range(1, total_pages + 1)

    page_numbers = sorted(set(page_numbers))

    chunks, metadatas, ids = [], [], []

    for page_number in page_numbers:
        page_chunks = split_text(
            pages[page_number - 1],
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
        )

        for i, chunk in enumerate(page_chunks):
            chunks.append(chunk)
            ids.append(f"{document_id}_p{page_number}_c{i}")
            metadatas.append({
                "document_id": document_id,
                "filename": filename,
                "chunk_index": i,
                "page_number": page_number,
                "total_pages": total_pages,
                "version": version,
            })

    # Embed first: if Ollama is down we keep the old chunks.
    embeddings = ollama_client.generate_embeddings(chunks) if chunks else []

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
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    return len(chunks)
