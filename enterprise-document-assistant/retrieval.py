
import re


def retrieve_chunks(question, chunks, top_k=3):

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    # Convert question into lowercase words
    question_words = set(
        re.findall(r"\b[a-zA-Z0-9]+\b", question.lower())
    )

    scored_chunks = []

    # Compare question words with every chunk
    for index, chunk in enumerate(chunks):

        chunk_words = set(
            re.findall(r"\b[a-zA-Z0-9]+\b", chunk.lower())
        )

        # Count matching words
        score = len(question_words.intersection(chunk_words))

        if score > 0:
            scored_chunks.append({
                "chunk_index": index,
                "score": score,
                "content": chunk
            })

    # Sort chunks by matching score (highest first)
    scored_chunks.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    # Return only the top matching chunks
    return scored_chunks[:top_k]
