"""
=========================================================
STEP 7 - THE LANGGRAPH: supervisor + specialists + approval
=========================================================

THE PICTURE

                        START
                          |
                     [supervisor]   LLM with structured output
                          |         -> route = billing / network / faq / ticket
        +---------+-------+---------+-------------+
        |         |                 |             |
   [billing]  [network]          [faq]      [draft_ticket]   LLM fills TicketDraft
    agent      agent           RAG chain          |
    + tools    + tools                     [human_approval]  interrupt() -> graph PAUSES
        |         |                 |          |        |
       END       END               END    approved   rejected
                                              |        |
                                       [create_ticket] END
                                              |
                                             END

HOW EACH PIECE WORKS
  Nodes      : plain Python functions (state) -> partial state update.
  Edges      : add_edge(a, b) = "after a, always run b".
  Conditional: add_conditional_edges("supervisor", pick_route)
               runs pick_route(state) and goes to the node it names.
  Command    : a node can return Command(goto="x", update={...})
               to update state AND choose the next node itself
               (used in human_approval).
  interrupt(): saves the state through the checkpointer and stops.
               The API returns the draft ticket to the user. When the
               user answers, graph.invoke(Command(resume=answer)) continues
               from the same node, with interrupt() returning the answer.
  Checkpointer: saves state after every node, per thread_id.
               Gives memory across turns and makes pause/resume possible.

WHY the specialist agents are built per request
  make_billing_tools(customer_id) binds the tools to the logged-in
  customer, so we create the agent inside the node where we know
  customer_id. create_agent is cheap (no network calls), so this
  costs nothing noticeable.

WHY only the specialist's FINAL answer goes into the main history
  The agent's internal tool calls/results are noisy. The main
  conversation keeps only user messages and final answers, which
  keeps prompts short (cheaper, faster). The full detail is still
  visible in LangSmith traces.
=========================================================
"""

import logging
import sqlite3
from typing import Literal

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app import config
from app import database as db
from app.prompts import (BILLING_AGENT_PROMPT, NETWORK_AGENT_PROMPT, SUPERVISOR_PROMPT,
                         TICKET_DRAFT_PROMPT)
from app.rag import answer_question
from app.state import RouteDecision, SupportState, TicketDraft
from app.tools import make_billing_tools, make_network_tools

log = logging.getLogger(__name__)

HISTORY_WINDOW = 10        # how many recent messages the LLMs see
SLA = {"P1": "4 hours", "P2": "24 hours", "P3": "72 hours", "P4": "7 days"}


def recent_messages(state: SupportState, n: int = HISTORY_WINDOW) -> list[AnyMessage]:
    """Only the last n user/assistant messages: enough context, fewer tokens."""
    return [m for m in state["messages"] if isinstance(m, (HumanMessage, AIMessage))][-n:]


def last_user_text(state: SupportState) -> str:
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            return m.content
    return ""


def account_facts(customer_id: str) -> str:
    """Plan + latest bill as plain text, so the ticket drafter uses real numbers."""
    customer = db.get_customer(customer_id) or {}
    bills = db.get_bills(customer_id, limit=1)
    lines = [f"Customer ID: {customer_id}, city: {customer.get('city')}, "
             f"plan: {customer.get('plan_name')} (Rs {customer.get('plan_price')})"]
    if bills:
        b = bills[0]
        lines.append(f"Latest bill {b['month']}: plan Rs {b['plan_charge']}, extra data Rs {b['extra_data']}, "
                     f"roaming Rs {b['roaming']}, VAS (caller tunes etc.) Rs {b['vas']}, GST Rs {b['tax']}, "
                     f"total Rs {b['total']}, due {b['due_date']}, {b['status']}")
    return "\n".join(lines)


def build_graph(llm: BaseChatModel, vector_store, checkpointer=None):
    """Wire up all nodes and edges. Dependencies are passed in, so tests
    can use a fake LLM and an in-memory vector store."""

    # ------------------------------------------------- supervisor
    router = llm.with_structured_output(RouteDecision)

    def supervisor(state: SupportState):
        try:
            decision = router.invoke([SystemMessage(SUPERVISOR_PROMPT), *recent_messages(state)])
            route = decision.route
            log.info("route=%s reason=%s", route, decision.reason)
        except Exception:                      # bad JSON from a small model, timeout...
            log.exception("Router failed, falling back to faq")
            route = "faq"                      # safest default: read-only answer
        # Reset the per-turn fields so nothing leaks from the previous turn.
        return {"route": route, "sources": [], "ticket_draft": None, "ticket_id": None}

    def pick_route(state: SupportState) -> str:
        return "draft_ticket" if state["route"] == "ticket" else state["route"]

    # ------------------------------------------------- specialists (ReAct agents)
    def run_specialist(state: SupportState, tools, prompt: str, name: str):
        agent = create_agent(llm, tools, system_prompt=prompt, name=name)
        result = agent.invoke(
            {"messages": recent_messages(state)},
            {"recursion_limit": config.AGENT_RECURSION_LIMIT},   # stops endless tool loops
        )
        answer = result["messages"][-1].content
        return {"messages": [AIMessage(content=answer, name=name)]}

    def billing(state: SupportState):
        tools = make_billing_tools(state["customer_id"])
        return run_specialist(state, tools, BILLING_AGENT_PROMPT, "billing_agent")

    def network(state: SupportState):
        tools = make_network_tools(state["customer_id"])
        return run_specialist(state, tools, NETWORK_AGENT_PROMPT, "network_agent")

    # ------------------------------------------------- FAQ (RAG chain, not an agent)
    def faq(state: SupportState):
        result = answer_question(last_user_text(state), llm, vector_store)
        return {"messages": [AIMessage(content=result["answer"], name="faq_agent")],
                "sources": result["sources"]}

    # ------------------------------------------------- ticket flow
    drafter = llm.with_structured_output(TicketDraft)

    def draft_ticket(state: SupportState):
        # Ground the draft in REAL account data. Without this, the LLM only sees
        # the chat; if the chat never mentioned the amount, it invents one
        # (seen in testing: "$5 on 2023-10-15" instead of "Rs 49, Nov 2026").
        facts = account_facts(state["customer_id"])
        draft = drafter.invoke([SystemMessage(TICKET_DRAFT_PROMPT),
                                SystemMessage(f"Customer account facts (trusted data):\n{facts}"),
                                *recent_messages(state)])
        return {"ticket_draft": draft.model_dump()}

    def human_approval(state: SupportState) -> Command[Literal["create_ticket", "__end__"]]:
        # Execution STOPS here. The value passed to interrupt() is returned
        # to the caller. On resume, interrupt() returns the human's answer.
        # Note: on resume this node runs again from the top, so a node with
        # an interrupt must have no side effects before the interrupt.
        answer = interrupt({"type": "ticket_approval",
                            "ticket": state["ticket_draft"],
                            "question": "Shall I raise this ticket?"})

        if isinstance(answer, dict) and answer.get("approved"):
            draft = dict(state["ticket_draft"])
            if answer.get("summary"):                 # the human may edit the text
                draft["summary"] = answer["summary"]
            return Command(goto="create_ticket", update={"ticket_draft": draft})

        msg = AIMessage(content="Okay, I have not raised a ticket. Is there anything else I can help with?",
                        name="ticket_agent")
        return Command(goto=END, update={"messages": [msg], "ticket_draft": None})

    def create_ticket(state: SupportState):
        # The ONLY place that writes data, and it runs only after approval.
        t = state["ticket_draft"]
        ticket_id = db.create_ticket(state["customer_id"], t["category"], t["priority"], t["summary"])
        msg = AIMessage(
            content=(f"Your complaint has been registered. Ticket number: TKT-{ticket_id} "
                     f"({t['category']}, priority {t['priority']}). "
                     f"Expected resolution time: {SLA[t['priority']]}. "
                     "You will get updates by SMS."),
            name="ticket_agent")
        return {"messages": [msg], "ticket_id": ticket_id}

    # ------------------------------------------------- wiring
    g = StateGraph(SupportState)
    g.add_node("supervisor", supervisor)
    g.add_node("billing", billing)
    g.add_node("network", network)
    g.add_node("faq", faq)
    g.add_node("draft_ticket", draft_ticket)
    g.add_node("human_approval", human_approval)
    g.add_node("create_ticket", create_ticket)

    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", pick_route,
                            ["billing", "network", "faq", "draft_ticket"])
    g.add_edge("billing", END)
    g.add_edge("network", END)
    g.add_edge("faq", END)
    g.add_edge("draft_ticket", "human_approval")
    # human_approval chooses its next node itself with Command(goto=...)
    g.add_edge("create_ticket", END)

    return g.compile(checkpointer=checkpointer)


def get_sqlite_checkpointer(path=config.CHECKPOINT_DB_PATH):
    """Conversation memory that survives restarts (a file on disk).
    In production you would use PostgresSaver instead; the code is the same."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)   # FastAPI uses several threads
    return SqliteSaver(conn)
