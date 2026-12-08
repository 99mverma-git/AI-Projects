import json

import document_store
from agent import DocumentAgent, sessions
from semantic_retrieval import retrieve_semantic_chunks
from tests.conftest import ScriptedChat, text, tool_call


def run(session, message, replies, **kwargs):
    chat = ScriptedChat(replies)
    result = DocumentAgent(chat_fn=chat, max_steps=4).run(session, message, **kwargs)
    return result, chat


def tool_results(chat_call):
    return [json.loads(m["content"]) for m in chat_call["messages"] if m["role"] == "tool"]


def test_question_answering_uses_search(indexed_document):
    session = sessions.create_session(indexed_document)

    result, chat = run(session, "How much annual leave?", [
        tool_call("search_document", query="annual leave days"),
        text("Employees get 20 days of annual leave (page 1)."),
    ])

    assert "20 days" in result["answer"]
    assert result["steps"][0]["tool"] == "search_document"
    assert any(s["page_number"] == 1 for s in result["sources"])

    found = tool_results(chat.calls[1])[0]["results"]
    assert found[0]["page_number"] == 1
    # The model was given the tool schemas.
    assert {t["function"]["name"] for t in chat.calls[0]["tools"]} >= {
        "search_document", "read_pages", "propose_edit", "apply_edits"
    }


def test_conversation_history_is_kept(indexed_document):
    session = sessions.create_session(indexed_document)
    run(session, "First question", [text("First answer")])

    reloaded = sessions.load_session(session["session_id"])
    _, chat = run(reloaded, "Follow up", [text("Second answer")])

    roles = [(m["role"], m["content"]) for m in chat.calls[0]["messages"][1:]]
    assert roles == [
        ("user", "First question"),
        ("assistant", "First answer"),
        ("user", "Follow up"),
    ]


def test_edit_requires_confirmation_then_applies(indexed_document):
    session = sessions.create_session(indexed_document)

    result, _ = run(session, "Change annual leave to 25 days", [
        tool_call("read_pages", start_page=1),
        tool_call("propose_edit", page_number=1, old_text="20 days",
                  new_text="25 days", reason="Increase annual leave"),
        text("I propose e1: '20 days' -> '25 days'. Shall I apply it?"),
    ])

    assert [e["edit_id"] for e in result["pending_edits"]] == ["e1"]
    assert result["current_version"] == 0
    assert "20 days" in document_store.get_text(indexed_document)

    # Next turn: the pending edit is visible to the model; user confirms.
    session = sessions.load_session(session["session_id"])
    result, chat = run(session, "yes, apply it", [
        tool_call("apply_edits", edit_ids=["e1"]),
        text("Done. Version 1 now says 25 days."),
    ])

    assert "e1 (page 1)" in chat.calls[0]["messages"][0]["content"]
    assert result["current_version"] == 1
    assert result["pending_edits"] == []
    assert "25 days of annual leave" in document_store.get_text(indexed_document)
    assert "20 days" in document_store.get_text(indexed_document, version=0)

    # The vector index now returns the edited text.
    chunks = retrieve_semantic_chunks("annual leave", indexed_document, top_k=1)
    assert "25 days" in chunks[0]["content"]


def test_tool_errors_are_returned_to_the_model(indexed_document):
    session = sessions.create_session(indexed_document)

    result, chat = run(session, "Fix the typo", [
        tool_call("propose_edit", page_number="1", old_text="not on page", new_text="x"),
        tool_call("propose_edit", page_number="1", old_text="manager", new_text="team lead"),
        text("Proposed e1."),
    ])

    assert "not found" in tool_results(chat.calls[1])[0]["error"]
    assert result["pending_edits"][0]["new_text"] == "team lead"


def test_tool_call_written_as_json_text_is_understood(indexed_document):
    session = sessions.create_session(indexed_document)

    result, _ = run(session, "How many pages?", [
        text('{"name": "get_document_info", "arguments": {}}'),
        text("The document has 2 pages."),
    ])

    assert result["steps"][0]["tool"] == "get_document_info"


def test_step_limit_forces_final_answer(indexed_document):
    session = sessions.create_session(indexed_document)
    loop = [tool_call("get_document_info")] * 4

    result, chat = run(session, "loop", [*loop, text("Final answer")])

    assert result["answer"] == "Final answer"
    assert chat.calls[-1]["tools"] is None


def test_auto_apply_changes_prompt(indexed_document):
    session = sessions.create_session(indexed_document)
    _, chat = run(session, "hi", [text("hello")], auto_apply=True)
    assert "auto-apply" in chat.calls[0]["messages"][0]["content"]
