import io

import docx
import pytest
from fastapi.testclient import TestClient

import main
from agent import DocumentAgent
from tests.conftest import ScriptedChat, text, tool_call


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.fixture
def uploaded(client, pdf_bytes):
    response = client.post(
        "/upload", files={"file": ("handbook.pdf", pdf_bytes, "application/pdf")}
    )
    assert response.status_code == 200, response.text
    return response.json()["document_id"]


def script(monkeypatch, replies):
    chat = ScriptedChat(replies)
    original = DocumentAgent.__init__

    def init(self, model=None, max_steps=None, chat_fn=None):
        original(self, model=model, max_steps=max_steps, chat_fn=chat)

    monkeypatch.setattr(DocumentAgent, "__init__", init)
    return chat


def test_document_survives_restart(client, uploaded):
    import vector_store
    vector_store.reset()  # simulate a fresh process

    response = client.get(f"/documents/{uploaded}")
    assert response.status_code == 200
    assert "annual leave" in response.json()["extracted_text"]
    assert client.get("/documents").json()["documents"][0]["document_id"] == uploaded


def test_agent_chat_edit_and_export(client, uploaded, monkeypatch):
    script(monkeypatch, [
        tool_call("propose_edit", page_number=2, old_text="two days",
                  new_text="three days", reason="Remote work policy"),
        text("Proposed e1. Apply?"),
    ])
    response = client.post("/agent/chat", json={
        "document_id": uploaded, "message": "Allow three remote days"
    })
    assert response.status_code == 200, response.text
    body = response.json()
    session_id = body["session_id"]
    assert body["pending_edits"][0]["edit_id"] == "e1"

    # Apply through the REST endpoint instead of the agent.
    response = client.post(f"/agent/sessions/{session_id}/edits/apply", json={})
    assert response.json()["version"] == 1

    versions = client.get(f"/documents/{uploaded}/versions").json()["versions"]
    assert versions[-1]["summary"] == "Remote work policy"

    md = client.get(f"/documents/{uploaded}/export?format=md").text
    assert "three days" in md and "## Page 2" in md

    original = client.get(f"/documents/{uploaded}/export?format=md&version=0").text
    assert "two days" in original

    response = client.get(f"/documents/{uploaded}/export?format=docx")
    assert response.status_code == 200
    paragraphs = [p.text for p in docx.Document(io.BytesIO(response.content)).paragraphs]
    assert any("three days" in p for p in paragraphs)


def test_session_history_endpoint(client, uploaded, monkeypatch):
    script(monkeypatch, [text("Hi"), text("Again")])
    first = client.post("/agent/chat", json={"document_id": uploaded, "message": "a"}).json()
    client.post("/agent/chat", json={
        "document_id": uploaded, "message": "b", "session_id": first["session_id"]
    })

    session = client.get(f"/agent/sessions/{first['session_id']}").json()
    assert [t["content"] for t in session["turns"]] == ["a", "Hi", "b", "Again"]


def test_errors(client, uploaded):
    assert client.get("/documents/nope").status_code == 404
    assert client.post("/agent/chat", json={"document_id": "nope", "message": "x"}).status_code == 404
    assert client.post("/agent/chat", json={
        "document_id": uploaded, "message": "x", "session_id": "missing"
    }).status_code == 404
    assert client.get(f"/documents/{uploaded}/export?format=pdf").status_code == 422


def test_web_ui_is_served(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "text/html" in page.headers["content-type"]
    assert "/static/app.js" in page.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/status").json()["status"] == "Application is running"
