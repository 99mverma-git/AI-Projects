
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

11. DOCUMENT AGENT (agentic AI):
    POST /agent/chat talks to an agent instead of a fixed
    pipeline. The LLM decides which tools to call (search,
    read pages, propose/apply edits), observes the results
    and repeats until it can answer. Conversation history is
    kept per session, so follow-up questions work.

12. EDITING AND VERSIONS:
    The agent proposes edits; the user confirms them; then a
    new version of the extracted text is saved and the edited
    pages are re-indexed. The original PDF is never changed.
    Any version can be exported to Markdown or DOCX.

=========================================================
TECHNOLOGIES USED:
=========================================================

- Python: Main programming language.
- FastAPI: Backend framework and REST API development.
- PyMuPDF: PDF text extraction.
- ChromaDB: Persistent vector database.
- Ollama: Runs language and embedding models locally.
- nomic-embed-text: Generates text embeddings.
- llama3.2:1b: Generates answers for the simple /ask endpoint.
- qwen2.5:7b (configurable): Tool-calling model for the agent.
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

AGENT PHASE:
Message -> LLM decides -> Tool (search / read / edit)
    -> Observation -> LLM decides ... -> Answer

=========================================================
STORAGE:
=========================================================

- Original PDF files: uploads/ directory.
- Embeddings, chunks and metadata: chroma_db/ directory.
- Document text and versions: documents/ directory.
- Chat sessions and pending edits: sessions/ directory.
- Ollama models: Managed locally by Ollama.

=========================================================
"""


from pathlib import Path
from typing import List, Literal, Optional
import uuid

import fitz
import requests
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import config
import document_store
import exporter
import ollama_client
from agent import DocumentAgent
from agent import edits as agent_edits
from agent import sessions
from indexing import index_pages
from semantic_retrieval import retrieve_semantic_chunks


# ---------------------------------------------------------
# 1. INITIALIZE APPLICATION
# ---------------------------------------------------------

app = FastAPI(
    title="Enterprise Document Assistant",
    description="RAG question answering and an agent that can answer "
                "questions about and edit PDF documents",
    version="3.0.0"
)


class AskRequest(BaseModel):
    document_id: str
    question: str


class ChatRequest(BaseModel):
    document_id: str
    message: str = Field(min_length=1)
    session_id: Optional[str] = Field(
        default=None,
        description="Omit to start a new conversation."
    )
    auto_apply: bool = Field(
        default=False,
        description="Apply proposed edits without asking for confirmation."
    )


class EditSelection(BaseModel):
    edit_ids: Optional[List[str]] = Field(
        default=None,
        description="Omit to select all pending edits."
    )


config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# The browser UI (plain HTML/CSS/JS, no build step) lives in static/.
STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _get_document_or_404(document_id):
    try:
        return document_store.get_document(document_id)
    except document_store.DocumentNotFound:
        raise HTTPException(status_code=404, detail="Document not found")


def _get_session_or_404(session_id):
    try:
        return sessions.load_session(session_id)
    except sessions.SessionNotFound:
        raise HTTPException(status_code=404, detail="Chat session not found")


def _ollama_error(error):
    if isinstance(error, requests.exceptions.Timeout):
        return HTTPException(status_code=504, detail="Ollama request timed out")
    if isinstance(error, requests.exceptions.ConnectionError):
        return HTTPException(
            status_code=503,
            detail="Unable to connect to Ollama. Make sure Ollama is running."
        )
    if isinstance(error, requests.exceptions.HTTPError) and error.response is not None:
        detail = error.response.text[:300]
        return HTTPException(status_code=502, detail=f"Ollama error: {detail}")
    return HTTPException(status_code=502, detail="Error communicating with Ollama")


# ---------------------------------------------------------
# 2. WEB UI AND STATUS ENDPOINTS
# ---------------------------------------------------------

@app.get("/", include_in_schema=False)
def web_ui():

    # Open http://127.0.0.1:8000 in a browser to use the chat UI.
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/status")
def status():

    return {
        "message": "Enterprise Document Assistant",
        "status": "Application is running",
        "models": {
            "embeddings": config.EMBED_MODEL,
            "ask": config.LLM_MODEL,
            "agent": config.AGENT_MODEL,
        }
    }


# ---------------------------------------------------------
# 3. PDF UPLOAD AND RAG INDEXING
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
        document = fitz.open(stream=contents, filetype="pdf")
        pages = [page.get_text() for page in document]
        document.close()
        document = None

        if not "".join(pages).strip():
            raise HTTPException(
                status_code=400,
                detail="No extractable text found in PDF"
            )

        document_id = str(uuid.uuid4())

        # Chunk, embed and store every page in ChromaDB.
        # Done before saving anything so a failure leaves no half-registered document.
        total_chunks = index_pages(document_id, file.filename, pages)

        if total_chunks == 0:
            raise HTTPException(
                status_code=400,
                detail="No text chunks could be generated"
            )

        # Save the original PDF (never modified afterwards).
        file_path = config.UPLOAD_DIR / f"{document_id}.pdf"
        file_path.write_bytes(contents)

        # Register the document and its original text (version 0).
        document_store.create_document(document_id, file.filename, file_path, pages)

        return {
            "message": "Document uploaded and indexed successfully",
            "document_id": document_id,
            "filename": file.filename,
            "total_pages": len(pages),
            "total_chunks": total_chunks,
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
# 4. DOCUMENT ENDPOINTS (persistent, versioned)
# ---------------------------------------------------------

@app.get("/documents")
def list_documents():

    return {"documents": document_store.list_documents()}


@app.get("/documents/{document_id}")
def get_document(document_id: str, version: Optional[int] = None):

    meta = _get_document_or_404(document_id)

    try:
        pages = document_store.get_pages(document_id, version)
    except document_store.DocumentNotFound:
        raise HTTPException(status_code=404, detail="Version not found")

    return {
        "document_id": document_id,
        "filename": meta["filename"],
        "total_pages": meta["total_pages"],
        "current_version": meta["current_version"],
        "version": meta["current_version"] if version is None else version,
        "extracted_text": "\n".join(pages)
    }


@app.get("/documents/{document_id}/versions")
def list_versions(document_id: str):

    _get_document_or_404(document_id)
    return {
        "document_id": document_id,
        "versions": document_store.list_versions(document_id)
    }


@app.get("/documents/{document_id}/export")
def export_document(
    document_id: str,
    format: Literal["md", "docx"] = Query("md"),
    version: Optional[int] = None,
):

    meta = _get_document_or_404(document_id)

    if version is None:
        version = meta["current_version"]

    try:
        pages = document_store.get_pages(document_id, version)
    except document_store.DocumentNotFound:
        raise HTTPException(status_code=404, detail="Version not found")

    stem = meta["filename"].rsplit(".", 1)[0]
    name = f"{stem}_v{version}"

    if format == "docx":
        content = exporter.to_docx(meta["filename"], pages, version)
        media_type = (
            "application/vnd.openxmlformats-officedocument."
            "wordprocessingml.document"
        )
    else:
        content = exporter.to_markdown(meta["filename"], pages, version)
        media_type = "text/markdown; charset=utf-8"

    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{name}.{format}"'}
    )


# ---------------------------------------------------------
# 5. RAG QUESTION-ANSWERING ENDPOINT (classic pipeline)
# ---------------------------------------------------------

@app.post("/ask")
def ask_question(request: AskRequest):

    try:

        # Step 1: Retrieve relevant chunks from the selected document.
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

        for chunk in retrieved_chunks:

            metadata = chunk["metadata"]

            context += f"""
Source: {metadata['filename']}
Page: {metadata['page_number']}

Content:
{chunk['content']}

-------------------------
"""

        # Step 4: Create the RAG prompt.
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
        answer = ollama_client.generate(
            prompt,
            options={"temperature": 0, "num_predict": 180}
        )

        # Step 6: Prepare source information.
        sources = [
            {
                "filename": chunk["metadata"]["filename"],
                "page_number": chunk["metadata"]["page_number"],
                "chunk_index": chunk["metadata"]["chunk_index"],
                "distance": chunk["distance"]
            }
            for chunk in retrieved_chunks
        ]

        return {
            "document_id": request.document_id,
            "question": request.question,
            "answer": answer,
            "retrieved_chunks": len(retrieved_chunks),
            "sources": sources
        }

    except HTTPException:
        raise

    except requests.exceptions.RequestException as error:
        raise _ollama_error(error)

    except Exception as error:
        print("Question answering error:", error)

        raise HTTPException(
            status_code=500,
            detail="Unable to answer the question"
        )


# ---------------------------------------------------------
# 6. DOCUMENT AGENT ENDPOINTS (agentic AI)
# ---------------------------------------------------------

@app.post("/agent/chat")
def agent_chat(request: ChatRequest):

    _get_document_or_404(request.document_id)

    if request.session_id:
        session = _get_session_or_404(request.session_id)
        if session["document_id"] != request.document_id:
            raise HTTPException(
                status_code=400,
                detail="This chat session belongs to a different document"
            )
    else:
        session = sessions.create_session(request.document_id)

    try:
        return DocumentAgent().run(session, request.message, auto_apply=request.auto_apply)

    except requests.exceptions.RequestException as error:
        raise _ollama_error(error)


@app.get("/agent/sessions/{session_id}")
def get_session(session_id: str):

    return _get_session_or_404(session_id)


@app.post("/agent/sessions/{session_id}/edits/apply")
def apply_pending_edits(session_id: str, selection: EditSelection = EditSelection()):

    session = _get_session_or_404(session_id)

    try:
        result = agent_edits.apply_edits(session, selection.edit_ids)
    except document_store.EditError as error:
        raise HTTPException(status_code=400, detail=str(error))

    sessions.save_session(session)
    return result


@app.post("/agent/sessions/{session_id}/edits/discard")
def discard_pending_edits(session_id: str, selection: EditSelection = EditSelection()):

    session = _get_session_or_404(session_id)
    discarded = agent_edits.discard_edits(session, selection.edit_ids)
    sessions.save_session(session)
    return {"discarded": [edit["edit_id"] for edit in discarded]}
