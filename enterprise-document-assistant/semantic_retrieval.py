"""
Semantic retrieval: find the chunks of ONE document that are
most similar in meaning to a question.

Question -> embedding (nomic-embed-text) -> ChromaDB nearest
neighbours, filtered by document_id.
"""

import ollama_client
from vector_store import get_collection


def retrieve_semantic_chunks(question, document_id, top_k=3):

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    collection = get_collection()

    # Never ask Chroma for more results than the document has.
    available = len(
        collection.get(where={"document_id": document_id}, include=[])["ids"]
    )

    if available == 0:
        return []

    question_embedding = ollama_client.generate_embedding(question)

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=min(top_k, available),
        where={"document_id": document_id},
        include=["documents", "metadatas", "distances"],
    )

    retrieved_chunks = []

    if results["documents"]:
        for index, chunk in enumerate(results["documents"][0]):
            retrieved_chunks.append({
                "content": chunk,
                "metadata": results["metadatas"][0][index],
                "distance": results["distances"][0][index],
            })

    return retrieved_chunks
