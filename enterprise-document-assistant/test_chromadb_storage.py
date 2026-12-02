import chromadb
import requests

# Create ChromaDB client
client = chromadb.PersistentClient(
    path="./chroma_db"
)

# Create a collection
collection = client.get_or_create_collection(
    name="employee_documents"
)


# Function to generate embeddings using Ollama
def generate_embedding(text):

    response = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model": "nomic-embed-text",
            "input": text
        }
    )

    response.raise_for_status()

    result = response.json()

    return result["embeddings"][0]


# Sample document chunks
chunks = [
    "Employees receive 20 days of annual leave.",
    "Employees receive medical insurance and health benefits.",
    "Employees must follow company security guidelines."
]


# Generate embeddings for all chunks
embeddings = []

for chunk in chunks:
    embedding = generate_embedding(chunk)
    embeddings.append(embedding)


# Store chunks and embeddings in ChromaDB
collection.add(
    ids=["chunk_1", "chunk_2", "chunk_3"],
    documents=chunks,
    embeddings=embeddings
)

print("Documents stored successfully!")
print("Total records:", collection.count())