"""
=========================================================
STEP 5 - RAG: answering from the company's policy documents
=========================================================

WHAT
    Retrieval-Augmented Generation over data/policies/*.md
    (billing rules, refunds, plans, roaming, outages ...).

WHY
    The LLM does not know TelcoOne's policies. If we just ask
    it, it will guess (hallucinate). RAG finds the relevant
    policy text first and tells the LLM: "answer ONLY from
    this text, and cite it".

HOW - two phases

  1) INGESTION (run once, or when documents change)
        load .md files
          -> split by headings (MarkdownHeaderTextSplitter)
             so each chunk belongs to one section
          -> split long sections into ~600-char chunks with
             100-char overlap (RecursiveCharacterTextSplitter)
             so no sentence is lost at a chunk boundary
          -> embed every chunk (nomic-embed-text via Ollama)
          -> store vectors + text + metadata in Chroma

  2) QUERY (every question)
        embed the question with the SAME embedding model
          -> Chroma returns the K most similar chunks
             (cosine similarity of the vectors)
          -> put those chunks in the prompt, numbered [1] [2]..
          -> LLM answers using only that context, with citations

WHY the FAQ "agent" is a fixed chain, not a tool-calling agent
    For policy questions the steps are always the same:
    retrieve, then answer. A fixed chain is cheaper, faster
    and more predictable than letting an LLM decide.
    Use agents only when the path really depends on the input.
=========================================================
"""

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from app import config
from app.prompts import FAQ_SYSTEM_PROMPT


# ---------------------------------------------------------
# Phase 1: ingestion
# ---------------------------------------------------------
def load_and_split(policy_dir=None) -> list[Document]:
    """Read every .md file and split it into section-aware chunks."""
    policy_dir = policy_dir or config.POLICY_DIR

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "title"), ("##", "section")])
    size_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)

    chunks: list[Document] = []
    for path in sorted(policy_dir.glob("*.md")):
        sections = header_splitter.split_text(path.read_text(encoding="utf-8"))
        for doc in size_splitter.split_documents(sections):
            doc.metadata["source"] = path.name          # used for citations
            # Contextual chunk header: the splitter REMOVES the headings from the
            # text, so a chunk like "- Basic 299: 20 GB data..." never contains the
            # word "plan" and "What plans do you offer?" failed to retrieve it
            # (found in the eval). Putting "title > section" back into the text
            # means the embedding knows what the chunk is about.
            header = " > ".join(v for k in ("title", "section") if (v := doc.metadata.get(k)))
            if header:
                doc.page_content = f"{header}\n{doc.page_content}"
            chunks.append(doc)
    return chunks


def get_vector_store(embeddings: Embeddings | None = None, persist: bool = True):
    """Open (or create) the Chroma collection."""
    from langchain_chroma import Chroma

    if embeddings is None:
        from app.llm import get_embeddings
        embeddings = get_embeddings()

    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(config.CHROMA_DIR) if persist else None,
        collection_metadata={"hnsw:space": "cosine"},   # cosine similarity
    )


def ingest(embeddings: Embeddings | None = None, persist: bool = True):
    """Rebuild the vector store from the policy files."""
    chunks = load_and_split()
    if not chunks:
        raise FileNotFoundError(f"No .md policy files found in {config.POLICY_DIR}")
    store = get_vector_store(embeddings, persist)
    store.reset_collection()                 # start clean, no duplicates
    # Stable IDs: re-running ingest replaces chunks instead of adding copies.
    ids = [f"{c.metadata['source']}-{i}" for i, c in enumerate(chunks)]
    store.add_documents(chunks, ids=ids)
    return store, len(chunks)


# ---------------------------------------------------------
# Phase 2: query
# ---------------------------------------------------------
def format_context(docs: list[Document]) -> str:
    """Number the chunks so the LLM can cite them as [1], [2] ..."""
    parts = []
    for i, d in enumerate(docs, start=1):
        where = d.metadata.get("section") or d.metadata.get("title", "")
        parts.append(f"[{i}] (source: {d.metadata['source']} - {where})\n{d.page_content}")
    return "\n\n".join(parts)


def answer_question(question: str, llm: BaseChatModel, store, k: int = config.RETRIEVE_K) -> dict:
    """Retrieve the top-k chunks and answer only from them."""
    docs = store.similarity_search(question, k=k)
    if not docs:
        return {"answer": "I could not find this in our policy documents.", "sources": []}

    messages = [
        SystemMessage(FAQ_SYSTEM_PROMPT),
        HumanMessage(f"Context:\n{format_context(docs)}\n\nCustomer question: {question}"),
    ]
    reply = llm.invoke(messages)
    sources = sorted({d.metadata["source"] for d in docs})
    return {"answer": reply.content, "sources": sources}


if __name__ == "__main__":
    _, n = ingest()
    print(f"Ingested {n} chunks into {config.CHROMA_DIR}")
