"""
End-to-end graph tests with a scripted LLM.
These test the WIRING: routing, tool loops, RAG, approval, memory.
"""

import pytest
from langchain_core.messages import ToolMessage

from app import database as db
from app.service import NothingToApproveError, PendingApprovalError
from app.state import RouteDecision, TicketDraft
from fakes import ScriptedLLM, tool_call


def route(name):
    return RouteDecision(route=name, reason="test")


def test_billing_route_calls_tool_and_answers(make_service):
    llm = ScriptedLLM(
        structured=[route("billing")],
        replies=[tool_call("get_bill_history", {"months": 2}),
                 "Your bill went up because of Rs 250 extra data and a Rs 49 caller tune."])
    service = make_service(llm)

    reply = service.chat("C1001", "s1", "Why is my bill so high?")

    assert reply["status"] == "answered"
    assert reply["route"] == "billing"
    assert "extra data" in reply["answer"]
    # The agent really ran the tool and saw real data from the DB:
    second_call_messages = llm.seen[1]
    tool_results = [m for m in second_call_messages if isinstance(m, ToolMessage)]
    assert "2026-11" in tool_results[0].content


def test_network_route_uses_outage_tool(make_service):
    llm = ScriptedLLM(
        structured=[route("network")],
        replies=[tool_call("check_my_area_outages"),
                 "There is an outage in Sector 62, Noida. Expected fix by 2 PM."])
    reply = make_service(llm).chat("C1001", "s1", "No internet since morning")
    assert reply["route"] == "network"
    assert "Sector 62" in reply["answer"]


def test_faq_route_uses_rag_and_returns_sources(make_service):
    llm = ScriptedLLM(structured=[route("faq")],
                      replies=["Billing disputes are investigated within 7 working days [1]."])
    reply = make_service(llm).chat("C1003", "s1", "How long does a billing dispute take?")
    assert reply["route"] == "faq"
    assert reply["sources"]                                  # citations returned
    assert all(s.endswith(".md") for s in reply["sources"])
    # The FAQ prompt contained numbered policy context:
    assert "[1] (source:" in llm.seen[0][1].content


def test_router_failure_falls_back_to_faq(make_service):
    llm = ScriptedLLM(structured=[ValueError("bad JSON")], replies=["Here is our policy."])
    reply = make_service(llm).chat("C1001", "s1", "hello?")
    assert reply["route"] == "faq"


def draft():
    return TicketDraft(category="billing", priority="P2",
                       summary="Customer disputes Rs 49 caller tune charge on Nov 2026 bill.")


def test_ticket_needs_approval_then_is_created(make_service):
    service = make_service(ScriptedLLM(structured=[route("ticket"), draft()]))

    reply = service.chat("C1001", "s1", "Raise a complaint about the caller tune charge")
    assert reply["status"] == "awaiting_approval"
    assert reply["ticket"]["priority"] == "P2"
    assert db.get_tickets("C1001") == []                     # NOTHING written yet

    done = service.approve("C1001", "s1", approved=True, summary="Edited by human")
    assert done["status"] == "answered"
    assert "TKT-" in done["answer"]
    tickets = db.get_tickets("C1001")
    assert len(tickets) == 1 and tickets[0]["summary"] == "Edited by human"


def test_ticket_drafter_sees_real_account_facts(make_service):
    # Regression test: the drafter once invented "$5 on 2023-10-15" because it
    # only saw the chat. It must now receive the real bill data.
    llm = ScriptedLLM(structured=[route("ticket"), draft()])
    make_service(llm).chat("C1001", "s1", "Raise a complaint about the caller tune charge")

    drafter_messages = [msgs for name, msgs in llm.structured_seen if name == "TicketDraft"][0]
    prompt_text = " ".join(m.content for m in drafter_messages)
    assert "VAS (caller tunes etc.) Rs 49.0" in prompt_text
    assert "2026-11" in prompt_text


def test_rejected_ticket_is_not_created(make_service):
    service = make_service(ScriptedLLM(structured=[route("ticket"), draft()]))
    service.chat("C1001", "s1", "Raise a complaint")
    done = service.approve("C1001", "s1", approved=False)
    assert "not raised" in done["answer"]
    assert db.get_tickets("C1001") == []


def test_cannot_chat_while_approval_pending(make_service):
    service = make_service(ScriptedLLM(structured=[route("ticket"), draft()]))
    service.chat("C1001", "s1", "Raise a complaint")
    with pytest.raises(PendingApprovalError):
        service.chat("C1001", "s1", "hello again")


def test_approve_without_pending_ticket(make_service):
    service = make_service(ScriptedLLM())
    with pytest.raises(NothingToApproveError):
        service.approve("C1001", "s1", approved=True)


def test_memory_across_turns_and_isolation(make_service):
    llm = ScriptedLLM(structured=[route("faq"), route("faq")],
                      replies=["Answer one [1].", "Answer two [1]."])
    service = make_service(llm)
    service.chat("C1001", "s1", "First question")
    service.chat("C1001", "s1", "Second question")

    history = service.history("C1001", "s1")
    assert [h["content"] for h in history] == [
        "First question", "Answer one [1].", "Second question", "Answer two [1]."]
    # Same session name, different customer -> different thread, empty history.
    assert service.history("C1002", "s1") == []
