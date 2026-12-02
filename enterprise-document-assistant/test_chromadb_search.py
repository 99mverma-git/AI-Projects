import chromadb
import requests

# Create ChromaDB client
client = chromadb.PersistentClient(
    path="./chroma_db"
)

# Get the existing collection
collection = client.get_or_create_collection(
    name="employee_documents"
)


# Generate embedding for user question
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


# User question
question = "What is the company's vacation policy?"


# Convert question into embedding
question_embedding = generate_embedding(question)


# Search for similar documents
results = collection.query(
    query_embeddings=[question_embedding],
    n_results=2
)


# Display retrieved documents
print("Retrieved documents:")

for document in results["documents"][0]:
    print(document)