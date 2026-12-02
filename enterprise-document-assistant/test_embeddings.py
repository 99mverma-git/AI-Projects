
import requests

# Text for which we want to generate an embedding
text = "Employees receive 20 days of annual leave."

# Send a request to Ollama's embedding API
response = requests.post(
    "http://localhost:11434/api/embed",
    json={
        "model": "nomic-embed-text",
        "input": text
    }
)

# Check whether the API request was successful
response.raise_for_status()

# Convert the API response into Python data
result = response.json()

# Extract the embedding vector
embedding = result["embeddings"][0]

# Display the results
print("Embedding generated successfully!")
print("Total dimensions:", len(embedding))
print("First 10 values:", embedding[:10])
