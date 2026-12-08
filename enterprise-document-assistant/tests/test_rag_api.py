import pytest
from fastapi.testclient import TestClient

import main
import ollama_client
from agent import DocumentAgent, sessions
from rag import loaders
from tests.conftest import ScriptedChat, text, tool_call
from tests.test_loaders import FakeResponse, make_docx


@pytest.fixture
def client():
    return TestClient(main.app)


def upload(client, name, data, mime="application/octet-stream"):
    response = client.post("/upload", files={"file": (name, data, mime)})
    assert response.status_code == 200, response.text
    return response.json()


@pytest.fixture
def library(client, pdf_bytes):
    pdf = upload(client, "handbook.pdf", pdf_bytes, "application/pdf")
    word = upload(client, "travel.docx", make_docx())
    sheet = upload(client, "staff.csv", b"name,laptop\nAsha,XJ-9\nBen,MacBook\n")
    return {"pdf": pdf["document_id"], "docx": word["document_id"], "csv": sheet["document_id"]}


def test_upload_many_formats(client, library):
    docs = {d["document_id"]: d for d in client.get("/documents").json()["documents"]}
    assert docs[library["docx"]]["source_type"] == "docx"
    assert docs[library["docx"]]["unit"] == "section"
    assert docs[library["pdf"]]["unit"] == "page"
    versions = client.get(f"/documents/{library['csv']}/versions").json()["versions"]
    assert versions[0]["summary"] == "Original text extracted from CSV file"

    bad = client.post("/upload", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert bad.status_code == 400 and "Unsupported" in bad.json()["detail"]


def test_search_endpoint_with_filters(client, library):
    body = client.post("/search", json={"query": "XJ-9 laptop"}).json()
    assert body["results"][0]["filename"] == "staff.csv"
    assert "Asha" in body["results"][0]["snippet"]
    assert body["trace"]["mode"] == "hybrid"

    only_pdf = client.post("/search", json={
        "query": "business class flights", "source_types": ["pdf"], "top_k": 10,
    }).json()["results"]
    assert {r["filename"] for r in only_pdf} <= {"handbook.pdf"}

    assert client.post("/search", json={"query": "x", "document_ids": ["missing"]}).status_code == 404


def test_ask_across_documents_with_citations(client, library, monkeypatch):
    prompts = []

    def fake_generate(prompt, **kwargs):
        prompts.append(prompt)
        return "Book business class for flights over six hours [1]."

    monkeypatch.setattr(ollama_client, "generate", fake_generate)

    body = client.post("/ask", json={
        "question": "When can I fly business class?",
        "document_ids": [library["docx"], library["pdf"]],
    }).json()

    assert body["answer"].endswith("[1].")
    first = body["citations"][0]
    assert first["filename"] == "travel.docx" and first["cited"] is True
    assert first["section"] == "Travel Policy"
    assert all(not c["cited"] for c in body["citations"][1:])
    assert "[1] travel.docx, section 1" in prompts[0]

    # The old single-document form still works.
    old = client.post("/ask", json={"document_id": library["pdf"], "question": "annual leave"})
    assert old.status_code == 200
    assert {s["filename"] for s in old.json()["sources"]} == {"handbook.pdf"}


def test_ingest_url_and_delete(client, monkeypatch):
    monkeypatch.setattr(loaders.requests, "get", lambda url, **kw: FakeResponse(
        b"<title>VPN Guide</title><h1>VPN</h1><p>Use the VPN when working off site.</p>",
        "text/html; charset=utf-8",
    ))
    body = client.post("/ingest/url", json={"url": "https://intranet.example.com/vpn"}).json()
    assert body["filename"] == "VPN Guide" and body["source_type"] == "web"
    doc_id = body["document_id"]
    assert client.get(f"/documents/{doc_id}").json()["extracted_text"].startswith("# VPN")

    found = client.post("/search", json={"query": "VPN off site"}).json()["results"]
    assert found and found[0]["document_id"] == doc_id

    assert client.delete(f"/documents/{doc_id}").status_code == 200
    assert client.get(f"/documents/{doc_id}").status_code == 404
    assert client.post("/search", json={"query": "VPN off site"}).json()["results"] == []

    bad = client.post("/ingest/url", json={"url": "ftp://example.com/file"})
    assert bad.status_code == 400


def test_status_reports_rag_settings(client):
    rag = client.get("/status").json()["rag"]
    assert rag["reranker"] == "none" and ".docx" in rag["formats"]


def test_agent_library_search(library):
    session = sessions.create_session(library["pdf"])
    chat = ScriptedChat([
        tool_call("search_library", query="XJ-9 laptop"),
        text("Asha has the XJ-9 (staff.csv, section 1)."),
    ])
    result = DocumentAgent(chat_fn=chat, max_steps=3).run(
        session, "Who has the XJ-9?", library_search=True
    )

    names = {t["function"]["name"] for t in chat.calls[0]["tools"]}
    assert "search_library" in names
    assert "search_library" in chat.calls[0]["messages"][0]["content"]
    assert result["sources"][0]["filename"] == "staff.csv"
    assert result["sources"][0]["document_id"] == library["csv"]


def test_agent_library_search_is_off_by_default(library):
    session = sessions.create_session(library["pdf"])
    chat = ScriptedChat([tool_call("search_library", query="XJ-9"), text("ok")])
    DocumentAgent(chat_fn=chat, max_steps=3).run(session, "Who has the XJ-9?")

    assert "search_library" not in {t["function"]["name"] for t in chat.calls[0]["tools"]}
    tool_reply = [m for m in chat.calls[1]["messages"] if m["role"] == "tool"][0]
    assert "Unknown tool" in tool_reply["content"]


def test_agent_search_filters(library):
    session = sessions.create_session(library["pdf"])
    chat = ScriptedChat([
        tool_call("search_document", query="employees", page_from="2", section="Benefits"),
        text("Medical insurance (page 2)."),
    ])
    result = DocumentAgent(chat_fn=chat, max_steps=3).run(session, "Benefits?")
    assert {s["page_number"] for s in result["sources"]} == {2}
    assert result["sources"][0]["section"] == "Benefits"
