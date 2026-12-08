"""
ChromaDB access.

One shared persistent client for the whole application.
Every chunk is stored with metadata (document_id, page_number,
chunk_index, ...) so we can filter searches to one document
and re-index a single page after an edit.
"""

import chromadb

import config


_client = None
_collection = None


def get_collection():
    global _client, _collection

    if _collection is None:
        config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        _collection = _client.get_or_create_collection(
            name=config.COLLECTION_NAME
        )

    return _collection


def reset():
    """Forget the cached client (used by tests that change DATA_DIR)."""

    global _client, _collection
    _client = None
    _collection = None
