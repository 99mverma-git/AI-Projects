import chromadb

# Create an in-memory ChromaDB client
client = chromadb.Client()

# Create a collection
collection = client.create_collection(
    name="test_documents"
)

# Display collection details
print("ChromaDB is working!")
print("Collection name:", collection.name)