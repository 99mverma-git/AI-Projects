
import chromadb
import requests


# ---------------------------------------------------------
# 1. INITIALIZE CHROMADB
# ---------------------------------------------------------

# Connect to the persistent ChromaDB database.
# This is the same database used by main.py.
chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)

# Get the collection containing document chunks,
# embeddings and metadata.
collection = chroma_client.get_or_create_collection(
    name="enterprise_documents"
)


# ---------------------------------------------------------
# 2. GENERATE QUESTION EMBEDDING
# ---------------------------------------------------------

def generate_embedding(text):

    # Convert the user's question into a numerical vector
    # using Ollama's nomic-embed-text model.

    response = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model": "nomic-embed-text",
            "input": text
        },
        timeout=120
    )

    response.raise_for_status()

    result = response.json()

    return result["embeddings"][0]


# ---------------------------------------------------------
# 3. SEMANTIC RETRIEVAL
# ---------------------------------------------------------

def retrieve_semantic_chunks(
    question,
    document_id,
    top_k=3
):

    # Validate the number of chunks to retrieve.
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    # Generate embedding for the user's question.
    question_embedding = generate_embedding(question)

    # Retrieve the most relevant chunks from ChromaDB.
    # The document_id filter ensures that we search
    # only within the selected PDF document.

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k,
        where={
            "document_id": document_id
        },
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    # Prepare the retrieved information.
    retrieved_chunks = []

    if results["documents"]:

        for index, chunk in enumerate(results["documents"][0]):

            retrieved_chunks.append({
                "content": chunk,
                "metadata": results["metadatas"][0][index],
                "distance": results["distances"][0][index]
            })

    return retrieved_chunks
