"""
=========================================================
STEP 9 - REST API (FastAPI)
=========================================================

WHAT
    POST /chat          send a message, get an answer
                        (or a ticket waiting for approval)
    POST /chat/approve  approve / reject the pending ticket
    GET  /history       conversation so far
    GET  /tickets       tickets created for the customer
    GET  /health        is the service up?

WHY an API
    The graph is just a Python object. Real users reach it
    through an app, a website or a WhatsApp bot, and all of
    those talk to an HTTP API. This is the "POC to production"
    step the job description talks about.

HOW
    - Pydantic models validate every request and response.
    - Endpoints are plain "def" (not async), so FastAPI runs
      them in a thread pool; the graph's blocking LLM calls
      don't block other requests.
    - Errors are mapped to clear HTTP codes:
        404 unknown customer, 409 approval pending / nothing to approve,
        502 the LLM provider failed.

SECURITY NOTE
    Here customer_id comes in the request body to keep the demo
    simple. In production it must come from authentication
    (a JWT / session), never from the client.

Run:  uvicorn app.api:app --reload   then open http://localhost:8000/docs
=========================================================
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from app import database as db
from app.service import NothingToApproveError, PendingApprovalError, build_default_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build the graph ONCE at startup (not per request).
    # Tests set app.state.service themselves before startup.
    if not getattr(app.state, "service", None):
        app.state.service = build_default_service()
    yield


app = FastAPI(title="TelcoOne Support Agent", version="1.0.0", lifespan=lifespan)


class ChatRequest(BaseModel):
    customer_id: str = Field(examples=["C1001"])
    session_id: str = Field(default="default", examples=["chat-1"])
    message: str = Field(min_length=1, max_length=2000, examples=["Why is my bill so high this month?"])


class ApproveRequest(BaseModel):
    customer_id: str
    session_id: str = "default"
    approved: bool
    summary: str | None = Field(default=None, description="Optional edited ticket summary")


class ChatResponse(BaseModel):
    status: str                       # "answered" or "awaiting_approval"
    route: str | None = None
    answer: str
    sources: list[str] = []
    ticket: dict | None = None        # filled when status == awaiting_approval
    ticket_id: int | None = None      # filled after a ticket is created


def _check_customer(customer_id: str):
    if not db.get_customer(customer_id):
        raise HTTPException(404, f"Unknown customer {customer_id}")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request):
    _check_customer(req.customer_id)
    try:
        return request.app.state.service.chat(req.customer_id, req.session_id, req.message)
    except PendingApprovalError as e:
        raise HTTPException(409, str(e))
    except Exception:
        log.exception("chat failed")
        raise HTTPException(502, "The AI service is temporarily unavailable. Please try again.")


@app.post("/chat/approve", response_model=ChatResponse)
def approve(req: ApproveRequest, request: Request):
    _check_customer(req.customer_id)
    try:
        return request.app.state.service.approve(req.customer_id, req.session_id,
                                                 req.approved, req.summary)
    except NothingToApproveError as e:
        raise HTTPException(409, str(e))
    except Exception:
        log.exception("approve failed")
        raise HTTPException(502, "The AI service is temporarily unavailable. Please try again.")


@app.get("/history")
def history(customer_id: str, request: Request, session_id: str = "default"):
    _check_customer(customer_id)
    return request.app.state.service.history(customer_id, session_id)


@app.get("/tickets")
def tickets(customer_id: str):
    _check_customer(customer_id)
    return db.get_tickets(customer_id)
