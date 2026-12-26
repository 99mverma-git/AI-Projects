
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

13. ADVANCED RAG (rag/ package):
    Upload PDF, DOCX, CSV, TXT, MD, HTML or a web URL.
    Structure-aware chunking, hybrid search (vectors + BM25
    with Reciprocal Rank Fusion), cross-encoder reranking,
    LLM query rewriting, metadata filters, multi-document
    search and numbered citations. See rag/__init__.py.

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
from indexing import delete_document as delete_document_chunks
from indexing import index_pages
from rag import citations as rag_citations
from rag import loaders, retriever
from rag.filters import SearchFilters
from rag.reranker import get_reranker


# ---------------------------------------------------------
# 1. INITIALIZE APPLICATION
# ---------------------------------------------------------

app = FastAPI(
    title="Enterprise Document Assistant",
    description="RAG question answering and an agent that can answer "
                "questions about and edit PDF documents",
    version="4.0.0"
)


class FilterFields(BaseModel):
    """Metadata filters shared by /ask and /search."""

    document_id: Optional[str] = Field(
        default=None, description="Search one document (kept for compatibility)."
    )
    document_ids: Optional[List[str]] = Field(
        default=None, description="Search several documents. Omit both to search all."
    )
    source_types: Optional[List[str]] = Field(
        default=None, description="e.g. [\"pdf\", \"docx\", \"web\"]"
    )
    page_from: Optional[int] = Field(default=None, ge=1)
    page_to: Optional[int] = Field(default=None, ge=1)
    section: Optional[str] = Field(
        default=None, description="Only chunks whose section heading contains this text."
    )

    def filters(self):
        ids = list(self.document_ids or [])
        if self.document_id and self.document_id not in ids:
            ids.append(self.document_id)
        return SearchFilters(
            document_ids=ids,
            source_types=[t.lower() for t in (self.source_types or [])],
            page_from=self.page_from,
            page_to=self.page_to,
            section=self.section or None,
        )


class AskRequest(FilterFields):
    question: str = Field(min_length=1)
    top_k: int = Field(default=4, ge=1, le=10)
    rewrite: Optional[bool] = Field(
        default=None, description="LLM query rewriting. Default: QUERY_REWRITE setting."
    )
    rerank: bool = True


class SearchRequest(FilterFields):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    rewrite: bool = False
    rerank: bool = True
    mode: Literal["hybrid", "vector", "keyword"] = "hybrid"


class UrlRequest(BaseModel):
    url: str = Field(min_length=8)


class ChatRequest(BaseModel):
    document_id: str
    message: str = Field(min_length=1)
    library_search: bool = Field(
        default=False,
        description="Let the agent also search every other document in the library."
    )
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
        },
        "rag": {
            "retrieval": "hybrid (vector + BM25, RRF fusion)",
            "reranker": get_reranker().name,
            "query_rewrite": config.QUERY_REWRITE,
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "formats": sorted(loaders.SUPPORTED_EXTENSIONS),
        },
    }


# ---------------------------------------------------------
# 3. INGESTION: FILE UPLOAD, WEB PAGES, RAG INDEXING
# ---------------------------------------------------------

def _ingest(loaded, filename, raw_bytes=None, extension=""):
    """Index a loaded document, then save the file and register it."""

    document_id = str(uuid.uuid4())

    # Chunk, embed and store every page in ChromaDB.
    # Done before saving anything so a failure leaves no half-registered document.
    total_chunks = index_pages(
        document_id, filename, loaded.pages,
        source_type=loaded.source_type, unit=loaded.unit,
    )

    if total_chunks == 0:
        raise HTTPException(status_code=400, detail="No text chunks could be generated")

    # Save the original file (never modified afterwards).
    file_path = ""
    if raw_bytes is not None:
        file_path = config.UPLOAD_DIR / f"{document_id}{extension}"
        file_path.write_bytes(raw_bytes)

    extra = {k: v for k, v in loaded.info.items() if k in ("url", "format", "ocr_pages", "rows")}
    if loaded.title:
        extra["title"] = loaded.title

    meta = document_store.create_document(
        document_id, filename, file_path, loaded.pages,
        source_type=loaded.source_type, unit=loaded.unit, extra=extra,
    )

    return {
        "message": "Document ingested and indexed successfully",
        "document_id": document_id,
        "filename": filename,
        "source_type": loaded.source_type,
        "unit": loaded.unit,
        "total_pages": len(loaded.pages),
        "total_chunks": total_chunks,
        "ocr_pages": loaded.info.get("ocr_pages", []),
        "stored_in_vector_database": True,
        "document": meta,
    }


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload a PDF, DOCX, TXT, MD, CSV or HTML file."""

    try:
        if not loaders.source_type_for(file.filename):
            allowed = ", ".join(sorted(loaders.SUPPORTED_EXTENSIONS))
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type. Allowed: {allowed}"
            )

        contents = await file.read()

        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        if len(contents) > config.MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail=f"File is larger than {config.MAX_UPLOAD_MB} MB"
            )

        # Extract text page by page (or section by section).
        loaded = loaders.load_bytes(file.filename, contents)
        extension = Path(file.filename).suffix.lower()

        return _ingest(loaded, file.filename, contents, extension)

    except HTTPException:
        raise

    except loaders.LoaderError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except requests.exceptions.RequestException:
        raise HTTPException(
            status_code=503,
            detail="Unable to generate embeddings. Check whether Ollama is running."
        )

    except Exception as error:
        print("Upload error:", error)

        raise HTTPException(
            status_code=500,
            detail="Unable to process and index the file"
        )

    finally:
        await file.close()


@app.post("/ingest/url")
def ingest_url(request: UrlRequest):
    """Download a web page (or a PDF/CSV/text link) and index it."""

    try:
        loaded = loaders.load_url(request.url.strip())
    except loaders.LoaderError as error:
        raise HTTPException(status_code=400, detail=str(error))

    filename = loaders.filename_for_url(request.url, loaded.title)

    try:
        return _ingest(loaded, filename)
    except requests.exceptions.RequestException:
        raise HTTPException(
            status_code=503,
            detail="Unable to generate embeddings. Check whether Ollama is running."
        )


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


@app.delete("/documents/{document_id}")
def delete_document(document_id: str):

    _get_document_or_404(document_id)
    delete_document_chunks(document_id)
    meta = document_store.delete_document(document_id)
    return {"deleted": document_id, "filename": meta["filename"]}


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
# 5. SEARCH AND RAG QUESTION ANSWERING (advanced pipeline)
# ---------------------------------------------------------

def _check_documents(filters):
    for document_id in filters.document_ids:
        _get_document_or_404(document_id)


@app.post("/search")
def search(request: SearchRequest):
    """
    Retrieval only (no LLM answer). Useful to see and compare
    what hybrid, vector-only and keyword-only search return.
    """

    filters = request.filters()
    _check_documents(filters)

    try:
        found = retriever.search(
            request.query,
            filters=filters,
            top_k=request.top_k,
            rewrite=request.rewrite,
            rerank=request.rerank,
            mode=request.mode,
        )
    except requests.exceptions.RequestException as error:
        raise _ollama_error(error)

    return {
        "query": request.query,
        "queries": found["queries"],
        "results": rag_citations.build_citations(found["results"]),
        "trace": found["trace"],
    }


ASK_PROMPT = """You are an enterprise document assistant.

Answer the question using ONLY the numbered sources below.

RULES:
1. After every fact, cite its source number in square brackets, like [1] or [2][3].
2. Include every relevant item when the question asks for lists, steps or features.
3. Use numbered points when there are multiple items.
4. Do not add information that is not in the sources.
5. If the sources do not contain the answer, reply exactly:
   "Information not found in the documents."

SOURCES:
{context}

QUESTION:
{question}

ANSWER:
"""


@app.post("/ask")
def ask_question(request: AskRequest):

    filters = request.filters()
    _check_documents(filters)
    rewrite = config.QUERY_REWRITE if request.rewrite is None else request.rewrite

    try:

        # Steps 1-4: rewrite -> hybrid search -> fuse -> rerank.
        found = retriever.search(
            request.question,
            filters=filters,
            top_k=request.top_k,
            rewrite=rewrite,
            rerank=request.rerank,
        )
        results = found["results"]

        if not results:
            raise HTTPException(
                status_code=404,
                detail="No relevant information found in the documents"
            )

        # Step 5: Numbered context + citation instructions.
        prompt = ASK_PROMPT.format(
            context=rag_citations.build_context(results),
            question=request.question,
        )

        # Step 6: Generate the grounded answer.
        answer = ollama_client.generate(
            prompt,
            options={"temperature": 0, "num_predict": 400}
        )

        citations = rag_citations.mark_used(
            rag_citations.build_citations(results), answer
        )

        return {
            "document_id": request.document_id,
            "question": request.question,
            "answer": answer,
            "retrieved_chunks": len(results),
            "citations": citations,
            # Kept for older clients.
            "sources": [
                {
                    "filename": c["filename"],
                    "page_number": c["page_number"],
                    "chunk_index": c["chunk_index"],
                    "section": c["section"],
                }
                for c in citations
            ],
            "queries": found["queries"],
            "trace": found["trace"],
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
        return DocumentAgent().run(
            session, request.message,
            auto_apply=request.auto_apply,
            library_search=request.library_search,
        )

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
