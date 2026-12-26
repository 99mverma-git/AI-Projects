
# Enterprise Document Assistant

An AI-powered document question-answering application built using Python, FastAPI, Ollama, and ChromaDB.

The application allows users to upload PDF documents and ask natural-language questions. It uses Retrieval-Augmented Generation (RAG) to retrieve relevant document content and generate context-based answers with source page references.

It also includes a **document agent** (agentic AI): a tool-calling LLM that holds a multi-turn conversation about a document, decides on its own when to search or read pages, and edits the document when asked, with the user confirming every change. Everything runs locally on Ollama.

## Features

- **Multi-format ingestion**: PDF (with OCR for scanned pages), Word (.docx), CSV, TXT, Markdown, HTML and any web page URL.
- **Structure-aware chunking**: chunks follow headings, paragraphs and sentences, with overlap, and remember their section.
- **Hybrid search**: vector search (meaning) + BM25 keyword search (exact terms), merged with Reciprocal Rank Fusion.
- **Reranking** with a local cross-encoder (optional install).
- **Query rewriting**: an LLM turns follow-up questions into standalone queries plus alternative phrasings.
- **Metadata filters** (documents, file type, page range, section) and **multi-document search**.
- **Numbered citations** in answers ([1], [2]) mapped to file, page/section and passage.
- Generate text embeddings using Ollama.
- Store document embeddings in ChromaDB.
- Perform semantic search to retrieve relevant chunks.
- Generate answers using an LLM through Ollama.
- Filter retrieval by document ID.
- Return source filename, page number, and chunk information.
- Persistent vector storage using ChromaDB.
- Persistent document registry: documents survive restarts.
- Document agent with tool calling, multi-turn chat history and source citations.
- Agent edits with a propose -> confirm -> apply workflow.
- Versioned edits (the original PDF is never changed) with re-indexing of edited pages.
- Export any version to Markdown or DOCX.
- Browser chat UI (no build step): upload, chat with citations, apply/reject edits, download versions.

## Advanced RAG (phase 1)

    file / URL --> loader --> pages --> structure-aware chunks
                                           |  "filename | section" header
                                           v
                                    embeddings (Ollama) --> ChromaDB
    question
       |-- query rewriting (LLM, optional) --> 1-3 queries
       |-- vector search (ChromaDB)  --+
       |-- keyword search (BM25)     --+--> Reciprocal Rank Fusion
                                              |
                                   cross-encoder rerank (optional)
                                              v
                              top chunks --> numbered context --> LLM
                                              v
                                   answer with [1] [2] citations

| Technique | Where | Why it matters |
|-----------|-------|----------------|
| Multi-format loaders | `rag/loaders.py` | Real companies have Word, CSV, web pages and scans, not only PDFs |
| OCR fallback | `rag/loaders.py` | Scanned PDF pages have no text layer; Tesseract reads them |
| Structure-aware chunking | `rag/chunker.py` | Never cuts mid-sentence; chunks keep their section heading |
| Contextual chunk headers | `rag/chunker.py` | Embedding "file / section" with each chunk helps short chunks match |
| BM25 (from scratch) | `rag/bm25.py` | Finds exact terms vectors miss: codes, names, numbers |
| Reciprocal Rank Fusion | `rag/fusion.py` | Merges rankings with different score scales |
| Cross-encoder reranking | `rag/reranker.py` | Reads question + passage together for precise ordering |
| Query rewriting / multi-query | `rag/query_rewriter.py` | Fixes vague follow-ups and raises recall |
| Metadata filters | `rag/filters.py` | Narrow by document, type, pages or section |
| Citations | `rag/citations.py` | Every claim points to a verifiable passage |

Try `POST /search` with `"mode": "vector"`, `"keyword"` and `"hybrid"` to compare
the three retrieval methods on your own documents. Each result shows its
vector rank, BM25 rank, fused score and rerank score.

**Optional extras on a Mac**

    pip install -r requirements-rerank.txt   # cross-encoder reranking (~1 GB, downloads a 90 MB model once)
    brew install tesseract                   # OCR for scanned PDFs

Without them the app still works: reranking is skipped and scanned pages stay empty.

Settings (environment variables): `CHUNK_SIZE` (800), `CHUNK_OVERLAP` (150),
`RERANKER` (`auto` / `cross-encoder` / `none`), `QUERY_REWRITE` (`true`),
`REWRITE_MODEL`, `OCR_ENABLED` (`true`), `RETRIEVAL_CANDIDATES` (20).

Documents uploaded before this version keep working. To give them the new
section-aware chunks, delete and upload them again.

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

## Document Agent

The `/ask` endpoint is a fixed pipeline: retrieve, then answer. The agent at
`/agent/chat` instead runs a reason -> act -> observe loop:

    User message
        |
        v
    LLM with tool schemas  --(no tool needed)-->  Final answer
        ^          |
        |     calls a tool
        |          v
        +--- tool result (search / read / edit)

Tools available to the agent:

| Tool | What it does |
|------|--------------|
| get_document_info | Filename, page count, current version, pending edits |
| search_document | Semantic search (ChromaDB) returning passages with page numbers |
| read_pages | Full current text of a page range |
| propose_edit | Validates a text replacement and stores it as a pending edit |
| apply_edits | Applies pending edits as a new version and re-indexes changed pages |
| discard_edits | Drops pending edits the user does not want |

Design choices:

- **Human in the loop.** The agent proposes edits and asks for confirmation.
  You can confirm in chat ("yes, apply it") or call the apply/discard
  endpoints directly. Set `auto_apply: true` on a chat request to skip
  confirmation.
- **Versioning.** Edits change the extracted text, never the PDF. Each apply
  creates a new version, and every version can be exported.
- **Self-correction.** Tool errors (text not found, ambiguous match, bad page)
  are returned to the model so it can retry.
- **Small-model friendly.** Whitespace-tolerant text matching, argument
  coercion, and a fallback for models that write tool calls as JSON text.

### Example conversation

    POST /agent/chat
    {"document_id": "...", "message": "How many days of annual leave do employees get?"}

    -> {"session_id": "abc", "answer": "Employees get 20 days of annual leave (page 1).",
        "steps": [{"tool": "search_document", ...}], "sources": [...], ...}

    POST /agent/chat
    {"document_id": "...", "session_id": "abc", "message": "Change it to 25 days"}

    -> {"answer": "I propose e1 on page 1: '20 days' -> '25 days'. Shall I apply it?",
        "pending_edits": [{"edit_id": "e1", ...}], ...}

    POST /agent/chat
    {"document_id": "...", "session_id": "abc", "message": "yes"}

    -> {"answer": "Applied. The document is now at version 1.", "current_version": 1, ...}

    GET /documents/{document_id}/export?format=docx

## Technology Stack

- Python 3.13
- FastAPI
- Ollama
- Llama 3.2 (1B) - LLM for the simple /ask endpoint
- Qwen 2.5 (7B, configurable) - tool-calling LLM for the agent
- Nomic Embed Text - Embedding Model
- ChromaDB
- PyMuPDF
- Requests

## Project Structure

enterprise-document-assistant/
|
|-- main.py                FastAPI endpoints
|-- config.py              Settings (models, paths) from environment variables
|-- ollama_client.py       Ollama embed / generate / chat calls
|-- vector_store.py        Shared ChromaDB collection
|-- indexing.py            Pages -> chunks -> embeddings -> ChromaDB
|-- rag/                   Advanced RAG: loaders, chunker, BM25, fusion,
|                          reranker, query rewriter, filters, citations, retriever
|-- semantic_retrieval.py  Plain vector search within one document (phase 0)
|-- document_store.py      Persistent documents, versions and text edits
|-- exporter.py            Markdown / DOCX export
|-- static/                Web UI (index.html, app.js, style.css)
|-- chunking.py
|-- retrieval.py           Keyword retrieval (early experiment)
|-- agent/
|   |-- document_agent.py  Tool-calling agent loop
|   |-- tools.py           Tool schemas and implementations
|   |-- prompts.py         System prompt
|   |-- edits.py           Propose / apply / discard edits
|   |-- sessions.py        Chat history and pending edits
|-- tests/                 Automated pytest suite (no Ollama needed)
|-- test_*.py              Manual experiment scripts (need Ollama)
|-- uploads/  documents/  sessions/  chroma_db/   (created at runtime)

## Prerequisites

- Python 3.13
- Ollama installed and running
- Git

Pull the required Ollama models:

    ollama pull llama3.2:1b
    ollama pull nomic-embed-text
    ollama pull qwen2.5:7b

The agent needs a model that supports tool calling. `qwen2.5:7b` is the
default; on a smaller machine try `qwen2.5:3b` or `llama3.2:3b`, or use
`llama3.1:8b` / `qwen3:8b`. Choose it with an environment variable:

    AGENT_MODEL=qwen2.5:3b uvicorn main:app --reload

Other settings (`OLLAMA_URL`, `EMBED_MODEL`, `LLM_MODEL`, `AGENT_MAX_STEPS`,
`DATA_DIR`) are documented in `config.py`.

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

Open the web UI in your browser:

    http://127.0.0.1:8000

That's it: there is nothing else to install or build. The page is plain
HTML/CSS/JavaScript in `static/`, served by the same FastAPI server.

For the raw API (handy for testing with curl), open Swagger UI:

    http://127.0.0.1:8000/docs

## Using the Web UI

![Web UI, dark theme](docs/ui-dark.png)

1. **Upload a PDF** by dropping it on the upload box (or clicking it). It is indexed with Ollama
   embeddings, then selected automatically.
2. **Pick a document** from the Documents list (all uploaded documents are
   kept between restarts).
3. **Chat** in the box at the bottom. Press Enter to send, Shift+Enter for a
   new line, or click one of the suggested questions. Each answer shows the
   pages it used as "p. N" source chips, and "How I worked it out" expands
   to show every tool call the agent made.
4. **Edits.** When you ask for a change (e.g. "Change 20 days to 25 days"),
   the agent proposes it and a *Proposed edits* panel shows the text
   before and after, with the changed words highlighted. Click **Apply** to save a new version, or **Reject** to drop
   it. Typing "yes" in the chat works too.
5. **Versions.** The Versions list shows every version with its summary.
   Download any of them as `.md` or `.docx`.
6. **Theme.** The sun/moon button in the top right switches between the
   dark and light themes (remembered by your browser).
7. **New chat** starts a fresh conversation. Otherwise the browser remembers
   your conversation per document, even after a page reload.

Answers come from your local Ollama model, so the first reply can take a
while (the model has to load). If you see "Unable to connect to Ollama",
start Ollama and try again.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | / | Web UI (open in a browser) |
| GET | /status | Application status and configured models |
| POST | /upload | Upload a PDF, DOCX, CSV, TXT, MD or HTML file |
| POST | /ingest/url | Download and index a web page (or a PDF/CSV link) |
| DELETE | /documents/{document_id} | Delete a document and its chunks |
| POST | /search | Retrieval only: hybrid / vector / keyword, with filters and scores |
| GET | /documents | List uploaded documents |
| GET | /documents/{document_id} | Document text (latest, or `?version=N`) |
| GET | /documents/{document_id}/versions | Version history with applied edits |
| GET | /documents/{document_id}/export | Download as `?format=md` or `docx` (optional `version`) |
| POST | /ask | RAG answer with numbered citations (one, several or all documents) |
| POST | /agent/chat | Chat with the document agent (Q&A and edits) |
| GET | /agent/sessions/{session_id} | Conversation history and pending edits |
| POST | /agent/sessions/{session_id}/edits/apply | Apply pending edits (all or `edit_ids`) |
| POST | /agent/sessions/{session_id}/edits/discard | Discard pending edits |

## Example Question

    {
      "question": "What is the annual leave entitlement?",
      "document_ids": ["DOC_ID_1", "DOC_ID_2"],
      "source_types": ["pdf", "docx"],
      "page_from": 1,
      "section": "leave"
    }

Every filter is optional; with none, all documents are searched. The API
returns the answer with `[n]` markers, a `citations` list (file, page or
section, heading, passage, scores, and whether the answer used it), the
rewritten queries and a retrieval trace.

In the web UI, turn on **Search all docs** to let the agent use its
`search_library` tool across every document.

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

## Running the Tests

The automated suite fakes Ollama (deterministic embeddings and a scripted
chat model), so it runs anywhere:

    pytest

## Future Enhancements

- Phase 2: provider-agnostic LLM layer, structured output, streaming, guardrails.
- Phase 3: multi-agent workflow (LangGraph), long-term memory, MCP server.
- Phase 4: RAG evaluation (RAGAS / DeepEval) and tracing.
- Authentication and user-level document access.
- Streaming agent responses.
- Write edits back into DOCX/PDF layout instead of plain text exports.

## Author

Developed as a Generative AI portfolio project.
