
# Enterprise Document Assistant

An AI-powered document question-answering application built using Python, FastAPI, Ollama, and ChromaDB.

The application allows users to upload PDF documents and ask natural-language questions. It uses Retrieval-Augmented Generation (RAG) to retrieve relevant document content and generate context-based answers with source page references.

## Features

- Upload PDF documents through REST APIs.
- Extract text from PDFs using PyMuPDF.
- Split extracted text into overlapping chunks.
- Generate text embeddings using Ollama.
- Store document embeddings in ChromaDB.
- Perform semantic search to retrieve relevant chunks.
- Generate answers using an LLM through Ollama.
- Filter retrieval by document ID.
- Return source filename, page number, and chunk information.
- Persistent vector storage using ChromaDB.

## Architecture

PDF Upload
    |
    v
Text Extraction (PyMuPDF)
    |
    v
Text Chunking
    |
    v
Embedding Generation (Ollama)
    |
    v
Vector Storage (ChromaDB)
    |
    v
User Question
    |
    v
Question Embedding
    |
    v
Semantic Retrieval
    |
    v
Relevant Context
    |
    v
LLM Answer Generation
    |
    v
Answer with Source References

## Technology Stack

- Python 3.13
- FastAPI
- Ollama
- Llama 3.2 (1B) - LLM
- Nomic Embed Text - Embedding Model
- ChromaDB
- PyMuPDF
- Requests

## Project Structure

enterprise-document-assistant/
|
|-- main.py
|-- chunking.py
|-- semantic_retrieval.py
|-- retrieval.py
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- uploads/
|-- chroma_db/
|-- test_*.py

## Prerequisites

- Python 3.13
- Ollama installed and running
- Git

Pull the required Ollama models:

    ollama pull llama3.2:1b
    ollama pull nomic-embed-text

## Installation

Clone the repository:

    git clone <your-github-repository-url>
    cd enterprise-document-assistant

Create a virtual environment:

    python3.13 -m venv venv

Activate it:

    source venv/bin/activate

Install dependencies:

    pip install -r requirements.txt

## Run the Application

Start Ollama if it is not already running.

Start FastAPI:

    uvicorn main:app --reload

Open Swagger UI:

    http://127.0.0.1:8000/docs

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | / | Application welcome endpoint |
| POST | /upload | Upload and process a PDF |
| GET | /documents/{document_id} | Retrieve document information |
| POST | /ask | Ask questions about an uploaded document |

## Example Question

    {
      "document_id": "YOUR_DOCUMENT_ID",
      "question": "What is the annual leave entitlement?"
    }

The API returns an answer along with retrieved chunk information and source page references.

## How RAG Works in This Project

1. A user uploads a PDF document.
2. The application extracts its text.
3. The text is split into smaller overlapping chunks.
4. Ollama converts each chunk into a numerical embedding.
5. ChromaDB stores the embeddings and metadata.
6. When a user asks a question, the question is converted into an embedding.
7. ChromaDB retrieves semantically similar chunks belonging to the selected document.
8. The retrieved context is passed to the LLM.
9. The LLM generates an answer based on the retrieved content.
10. The API returns the answer and source references.

## Future Enhancements

- Support for DOCX and additional document formats.
- Improved answer evaluation and relevance filtering.
- Authentication and user-level document access.
- Frontend interface for document upload and chat.
- Automated RAG evaluation.

## Author

Developed as a Generative AI portfolio project.
