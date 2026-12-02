
from retrieval import retrieve_chunks

chunks = [
    "The company provides 20 days of annual leave to employees.",
    "Employees receive medical insurance and health benefits.",
    "The leave policy allows employees to request sick leave.",
    "The company provides performance bonuses every year.",
    "Employees must follow security guidelines."
]

question = "What is the company leave policy?"

results = retrieve_chunks(question, chunks, top_k=3)

print("Question:", question)
print("\nRetrieved chunks:")

for result in results:
    print("\nChunk index:", result["chunk_index"])
    print("Matching score:", result["score"])
    print("Content:", result["content"])
