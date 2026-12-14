"""API tests: HTTP status codes and response shapes."""

import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.state import RouteDecision, TicketDraft
from fakes import ScriptedLLM


@pytest.fixture
def client(make_service):
    def _client(llm):
        app.state.service = make_service(llm)
        return TestClient(app)
    yield _client
    app.state.service = None


def test_health(client):
    assert client(ScriptedLLM()).get("/health").json() == {"status": "ok"}


def test_unknown_customer_is_404(client):
    r = client(ScriptedLLM()).post("/chat", json={"customer_id": "X999", "message": "hi"})
    assert r.status_code == 404


def test_empty_message_is_rejected(client):
    r = client(ScriptedLLM()).post("/chat", json={"customer_id": "C1001", "message": ""})
    assert r.status_code == 422


def test_ticket_flow_over_http(client):
    c = client(ScriptedLLM(structured=[
        RouteDecision(route="ticket", reason="asked"),
        TicketDraft(category="network", priority="P3", summary="Slow data in Sector 62.")]))

    r = c.post("/chat", json={"customer_id": "C1001", "message": "Raise a complaint"})
    assert r.json()["status"] == "awaiting_approval"

    assert c.post("/chat", json={"customer_id": "C1001", "message": "hi"}).status_code == 409

    r = c.post("/chat/approve", json={"customer_id": "C1001", "approved": True})
    assert r.status_code == 200 and r.json()["ticket_id"] == 1
    assert c.get("/tickets", params={"customer_id": "C1001"}).json()[0]["priority"] == "P3"


def test_llm_failure_is_502(client):
    c = client(ScriptedLLM(structured=[RouteDecision(route="billing", reason="x")], replies=[]))
    r = c.post("/chat", json={"customer_id": "C1001", "message": "my bill?"})
    assert r.status_code == 502
