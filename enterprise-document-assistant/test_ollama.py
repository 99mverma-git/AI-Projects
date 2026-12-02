
"""
PURPOSE:
Test communication between a Python application
and an LLM running locally through Ollama.

MODEL:
llama3.2:1b

OLLAMA API:
http://localhost:11434/api/generate
"""

# Import requests to send HTTP requests
import requests


# Ollama's local API endpoint
OLLAMA_URL = "http://localhost:11434/api/generate"


# Function to send a question to the LLM
def ask_llm(question):

    # Prepare the request payload
    payload = {
        "model": "llama3.2:1b",
        "prompt": question,
        "stream": False
    }

    # Send POST request to Ollama
    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=120
    )

    # Raise an error if the API request failed
    response.raise_for_status()

    # Convert JSON response into a Python dictionary
    result = response.json()

    # Return only the generated answer
    return result["response"]


# Main program execution
if __name__ == "__main__":

    question = "Explain REST API in simple terms."

    answer = ask_llm(question)

    print("\nQuestion:", question)

    print("\nLLM Answer:", answer)
