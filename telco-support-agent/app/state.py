"""
=========================================================
STEP 6 - GRAPH STATE and STRUCTURED OUTPUT SCHEMAS
=========================================================

WHAT
    SupportState is the single object that flows through the
    graph. Every node READS it and returns a PARTIAL update
    (only the keys it changes).

WHY a typed state
    It is the "contract" between nodes. You can look at this
    one class and know everything the system remembers about
    a conversation.

HOW updates are merged (reducers)
    - "messages" comes from MessagesState and uses the
      add_messages reducer: a node returning {"messages": [msg]}
      APPENDS msg to the history instead of replacing it.
    - Every other key has no reducer, so a returned value
      simply OVERWRITES the old value.

    The checkpointer saves this whole state after every node,
    keyed by thread_id. That is the conversation memory.

STRUCTURED OUTPUT (RouteDecision, TicketDraft)
    llm.with_structured_output(RouteDecision) makes the LLM
    return a validated Pydantic object instead of free text.
    Routing on free text ("I think it's billing...") is
    fragile; routing on a Literal field is reliable, and
    Pydantic rejects anything outside the allowed values.
=========================================================
"""

from typing import Literal

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field

Route = Literal["billing", "network", "faq", "ticket"]


class SupportState(MessagesState):
    customer_id: str                 # set by the API from the logged-in user
    route: Route | None              # supervisor's decision for the current turn
    sources: list[str]               # policy files used by the FAQ agent
    ticket_draft: dict | None        # ticket waiting for human approval
    ticket_id: int | None            # set after the ticket is created


class RouteDecision(BaseModel):
    """Which specialist should handle the customer's latest message."""
    route: Route = Field(description="billing, network, faq or ticket")
    reason: str = Field(description="One short sentence explaining the choice")


class TicketDraft(BaseModel):
    """A complaint ticket prepared from the conversation."""
    category: Literal["billing", "network", "sim", "other"]
    priority: Literal["P1", "P2", "P3", "P4"]
    summary: str = Field(description="1-2 sentences a support engineer can act on")
