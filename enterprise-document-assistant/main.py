
"""
=========================================================
PROJECT: ENTERPRISE DOCUMENT ASSISTANT
=========================================================

PURPOSE:
This application allows users to upload enterprise PDF
documents and ask questions about their contents using AI.

HOW THE APPLICATION WORKS (END-TO-END):

1. PDF UPLOAD:
   FastAPI receives a PDF file from the user.

2. TEXT EXTRACTION:
   PyMuPDF extracts text from all pages of the PDF.

3. TEXT CHUNKING:
   The extracted text is divided into smaller sections
   using chunking.py. These sections are called chunks.

4. EMBEDDING GENERATION:
   Ollama's nomic-embed-text model converts each chunk
   into a numerical representation called an embedding.
   These embeddings capture the semantic meaning of text.

5. VECTOR DATABASE STORAGE:
   ChromaDB stores the embeddings, original text chunks
   and metadata such as filename and document ID.
   Persistent storage allows this data to survive restarts.

6. QUESTION PROCESSING:
   When a user asks a question, the application converts
   that question into an embedding using the same model.

7. SEMANTIC RETRIEVAL:
   ChromaDB compares the question embedding with stored
   chunk embeddings and retrieves the most relevant chunks.
   Retrieval is restricted to the selected document ID.

8. CONTEXT AUGMENTATION:
   The retrieved chunks are added to a prompt along with
   the user's question. This provides relevant document
   information to the language model.

9. ANSWER GENERATION:
   Ollama's llama3.2:1b language model generates an answer
   using the retrieved document context.

10. RESPONSE:
    FastAPI returns the generated answer and source details
    to the user.

=========================================================
TECHNOLOGIES USED:
=========================================================

- Python: Main programming language.
- FastAPI: Backend framework and REST API development.
- PyMuPDF: PDF text extraction.
- ChromaDB: Persistent vector database.
- Ollama: Runs language and embedding models locally.
- nomic-embed-text: Generates text embeddings.
- llama3.2:1b: Generates answers from retrieved context.
- Pydantic: Validates incoming API request data.

=========================================================
RAG ARCHITECTURE:
=========================================================

RAG = Retrieval-Augmented Generation

INDEXING PHASE:
PDF -> Text Extraction -> Chunking -> Embeddings
    -> ChromaDB Storage

QUERY PHASE:
Question -> Question Embedding -> Semantic Retrieval
    -> Relevant Context -> LLM -> Answer

=========================================================
STORAGE:
=========================================================

- Original PDF files: uploads/ directory.
- Embeddings, chunks and metadata: chroma_db/ directory.
- Temporary document information: Python dictionary.
- Ollama models: Managed locally by Ollama.

=========================================================
"""


from fastapi import FastAPI, UploadFile, File, HTTPException
from pathlib import Path
from pydantic import BaseModel
from chunking import split_text
from semantic_retrieval import retrieve_semantic_chunks
import chromadb
import fitz
import uuid
import requests


# ---------------------------------------------------------
# 1. INITIALIZE APPLICATION
# ---------------------------------------------------------

app = FastAPI(
    title="Enterprise Document Assistant",
    description="Upload, process, store and retrieve PDF documents using RAG",
    version="2.0.0"
)


class AskRequest(BaseModel):
    document_id: str
    question: str


# ---------------------------------------------------------
# 2. INITIALIZE STORAGE
# ---------------------------------------------------------

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Persistent ChromaDB client.
# Data remains saved even after the application restarts.
chroma_client = chromadb.PersistentClient(path="./chroma_db")

collection = chroma_client.get_or_create_collection(
    name="enterprise_documents"
)

# Temporary application-level document information.
documents = {}


# ---------------------------------------------------------
# 3. GENERATE EMBEDDINGS
# ---------------------------------------------------------

def generate_embeddings(texts):

    response = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model": "nomic-embed-text",
            "input": texts
        },
        timeout=120
    )

    response.raise_for_status()

    return response.json()["embeddings"]


# ---------------------------------------------------------
# 4. HOME ENDPOINT
# ---------------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Enterprise Document Assistant",
        "status": "Application is running"
    }



# ---------------------------------------------------------
# 5. PDF UPLOAD AND RAG INDEXING
# ---------------------------------------------------------

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    document = None

    try:

        # Validate file extension.
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail="Only PDF files are allowed"
            )

        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty"
            )

        # Extract text page by page.
        document = fitz.open(
            stream=contents,
            filetype="pdf"
        )

        extracted_text = ""
        page_texts = []

        for page_number, page in enumerate(document, start=1):

            page_text = page.get_text()

            extracted_text += page_text + "\n"

            page_texts.append({
                "page_number": page_number,
                "text": page_text
            })

        page_count = len(document)

        document.close()
        document = None

        if not extracted_text.strip():
            raise HTTPException(
                status_code=400,
                detail="No extractable text found in PDF"
            )

        # Generate document ID.
        document_id = str(uuid.uuid4())

        # Save original PDF.
        file_path = UPLOAD_DIR / f"{document_id}.pdf"
        file_path.write_bytes(contents)

        # Split each page into chunks.
        # This allows us to preserve the original page number.
        chunks = []
        chunk_pages = []

        for page in page_texts:

            page_chunks = split_text(
                page["text"],
                chunk_size=500,
                chunk_overlap=100
            )

            for chunk in page_chunks:

                chunks.append(chunk)
                chunk_pages.append(page["page_number"])

        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="No text chunks could be generated"
            )

        # Generate an embedding for every chunk.
        embeddings = generate_embeddings(chunks)

        # Create unique IDs for every chunk.
        chunk_ids = [
            f"{document_id}_chunk_{i}"
            for i in range(len(chunks))
        ]

        # Store metadata alongside every chunk.
        metadatas = [
            {
                "document_id": document_id,
                "filename": file.filename,
                "chunk_index": i,
                "page_number": chunk_pages[i],
                "total_pages": page_count
            }
            for i in range(len(chunks))
        ]

        # Store chunks, embeddings and metadata in ChromaDB.
        collection.upsert(
            ids=chunk_ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )

        # Keep document information in application memory.
        documents[document_id] = {
            "filename": file.filename,
            "total_pages": page_count,
            "extracted_text": extracted_text,
            "chunks": chunks,
            "file_path": str(file_path)
        }

        return {
            "message": "Document uploaded and indexed successfully",
            "document_id": document_id,
            "filename": file.filename,
            "total_pages": page_count,
            "total_chunks": len(chunks),
            "stored_in_vector_database": True
        }

    except HTTPException:
        raise

    except requests.exceptions.RequestException:
        raise HTTPException(
            status_code=503,
            detail="Unable to generate embeddings. Check whether Ollama is running."
        )

    except Exception as error:
        print("Upload error:", error)

        raise HTTPException(
            status_code=500,
            detail="Unable to process and index PDF"
        )

    finally:

        if document is not None:
            document.close()

        await file.close()


# ---------------------------------------------------------
# 6. DOCUMENT RETRIEVAL ENDPOINT
# ---------------------------------------------------------

@app.get("/documents/{document_id}")
def get_document(document_id: str):

    document = documents.get(document_id)

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found in application memory"
        )

    return {
        "document_id": document_id,
        "filename": document["filename"],
        "total_pages": document["total_pages"],
        "extracted_text": document["extracted_text"]
    }


# ---------------------------------------------------------
# 7. RAG QUESTION-ANSWERING ENDPOINT
# ---------------------------------------------------------

@app.post("/ask")
def ask_question(request: AskRequest):

    try:

        # Step 1: Retrieve relevant chunks from the selected document.
        # Semantic retrieval and document filtering are handled
        # inside semanticretrieval.py.

        retrieved_chunks = retrieve_semantic_chunks(
            question=request.question,
            document_id=request.document_id,
            top_k=3
        )

        # Step 2: Check whether any relevant chunks were found.
        if not retrieved_chunks:
            raise HTTPException(
                status_code=404,
                detail="No relevant information found in the document"
            )

        # Step 3: Prepare retrieved chunks as context for the LLM.
        context = ""
        
        for index, chunk in enumerate(retrieved_chunks):

            metadata = chunk["metadata"]

            context += f"""
Source: {metadata['filename']}
Chunk number: {metadata['chunk_index']}

Content:
{chunk['content']}

-------------------------
"""

        print("\n========== RETRIEVED CONTEXT ==========")

        for index, chunk in enumerate(retrieved_chunks):
            print(f"\nChunk {index + 1}:")
            print(chunk["content"])

        print("\n=======================================")

        # Step 4: Create the RAG prompt.
        # The LLM receives only the retrieved document context.

        prompt = f"""
You are an enterprise document assistant.

Answer the user's question using ONLY the provided context.

IMPORTANT INSTRUCTIONS:
1. Identify all relevant facts in the context before answering.
2. Do not omit any important points that answer the question.
3. If the question asks about improvements, features, benefits,
   steps, or multiple items, include EVERY relevant item.
4. Use numbered bullet points when explaining multiple items.
5. Do not add information that is not present in the context.
6. If the answer is not available in the context, say:
   "Information not found in the document."

CONTEXT:
{context}

QUESTION:
{request.question}

ANSWER:
"""

        # Step 5: Send the retrieved context to Ollama.
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3.2:1b",
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0,
                    "num_predict": 180
                }
            },
            timeout=120
        )

        response.raise_for_status()

        answer = response.json()["response"].strip()

        # Step 7: Prepare source information.
        sources = [
            {
                "filename": chunk["metadata"]["filename"],
                "page_number": chunk["metadata"]["page_number"],
                "chunk_index": chunk["metadata"]["chunk_index"],
                "distance": chunk["distance"]
            }
            for chunk in retrieved_chunks
        ]

        # Step 8: Return the final response.
        return {
            "document_id": request.document_id,
            "question": request.question,
            "answer": answer,
            "retrieved_chunks": len(retrieved_chunks),
            "sources": sources
        }

    except HTTPException:
        raise

    except requests.exceptions.Timeout:
        raise HTTPException(
            status_code=504,
            detail="LLM or embedding request timed out"
        )

    except requests.exceptions.ConnectionError:
        raise HTTPException(
            status_code=503,
            detail="Unable to connect to Ollama. Make sure Ollama is running."
        )

    except requests.exceptions.RequestException:
        raise HTTPException(
            status_code=502,
            detail="Error communicating with Ollama"
        )

    except Exception as error:
        print("Question answering error:", error)

        raise HTTPException(
            status_code=500,
            detail="Unable to answer the question"
        )
