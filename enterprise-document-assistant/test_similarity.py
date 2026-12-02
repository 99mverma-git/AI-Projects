import requests
import math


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


def cosine_similarity(vector_a, vector_b):

    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    magnitude_a = math.sqrt(sum(a * a for a in vector_a))

    magnitude_b = math.sqrt(sum(b * b for b in vector_b))

    similarity = dot_product / (magnitude_a * magnitude_b)

    return similarity


# Three example sentences
sentence_a = "Employees receive 20 days of annual leave."

sentence_b = "Staff members get 20 days of vacation."

sentence_c = "The company provides medical insurance."


# Generate embeddings
embedding_a = generate_embedding(sentence_a)
embedding_b = generate_embedding(sentence_b)
embedding_c = generate_embedding(sentence_c)


# Compare similarities
print(
    "A vs B:",
    cosine_similarity(embedding_a, embedding_b)
)

print(
    "A vs C:",
    cosine_similarity(embedding_a, embedding_c)
)