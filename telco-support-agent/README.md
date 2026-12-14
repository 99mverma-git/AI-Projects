# TelcoOne Support Agent: a multi-agent assistant built with LangGraph

A customer-support assistant for a (fictional) telecom company, built as a **multi-agent system with LangGraph**.
A supervisor agent reads each customer message and sends it to the right specialist:

| Specialist | What it does | How |
|---|---|---|
| **Billing agent** | Explains the customer's own bill, charges, usage and plan | ReAct agent with 4 read-only tools on the billing DB |
| **Network agent** | Checks outages, gives ETAs or troubleshooting steps | ReAct agent with 3 tools on the outage DB |
| **FAQ agent** | Answers policy questions with citations | RAG over policy documents (Chroma + local embeddings) |
| **Ticket agent** | Drafts a complaint ticket, waits for **human approval**, then creates it | Structured output + LangGraph `interrupt()` |

It runs **100% free**: Ollama (local) or Groq (free tier) for the LLM, local embeddings, SQLite, Chroma, and LangSmith's free plan for tracing and evaluation.

> New to the code? Read **[docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md)**. It explains every step (what, why, how) and follows one real request through the whole system.

---

## Architecture

```
Customer ──> FastAPI /chat ──> LangGraph
                                  │
                             [supervisor]  ── structured output: RouteDecision
                                  │
      ┌──────────────┬────────────┼──────────────┬─────────────────────┐
      ▼              ▼            ▼              ▼                     │
  [billing]      [network]      [faq]      [draft_ticket]              │
  ReAct agent    ReAct agent    RAG chain        │                     │
  + 4 tools      + 3 tools      Chroma     [human_approval] ◄── interrupt(): graph pauses,
      │              │            │          │         │                API returns the draft
     END            END          END     approved   rejected
                                             │         │
                                     [create_ticket]  END
                                             │
                                            END

 State is saved after every node by a SQLite checkpointer (memory per thread_id).
 Every LLM call, tool call and route decision is traced in LangSmith.
```

## Main design decisions

- **Supervisor + specialists, not one big agent.** Each specialist has a focused prompt and only 3–4 tools, so it chooses the right tool more often.
- **Routing uses structured output** (a Pydantic `Literal` field), not free text. If the router fails, it falls back to the safe, read-only FAQ route.
- **Tools are bound to the logged-in customer.** `customer_id` is never a tool argument, so the LLM cannot read another customer's data, even if a user asks it to.
- **No text-to-SQL.** Tools run fixed, parameterised queries. The LLM chooses *which* tool to call, never *what SQL* runs.
- **FAQ is a chain, not an agent.** Policy questions always follow "retrieve, then answer", so a fixed chain is cheaper and more predictable.
- **Human-in-the-loop on the only write action.** A ticket is created only after approval. Reading data needs no approval; changing data does.
- **The provider is swappable.** `LLM_PROVIDER=ollama|groq` is a config change; no agent code changes.

## Quick start

**1. Install**
```bash
cd telco-support-agent
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # then edit .env
```

**2. Pick a free LLM**
```bash
# Option A - local (default): install Ollama from https://ollama.com, then
ollama pull qwen2.5:7b
ollama pull nomic-embed-text        # needed for RAG embeddings in both options

# Option B - Groq free tier: put LLM_PROVIDER=groq, LLM_MODEL=llama-3.3-70b-versatile
#            and GROQ_API_KEY in .env (still run: ollama pull nomic-embed-text)
```

**3. Build the database and the vector index**
```bash
python -m app.database      # creates data/telco.db with 3 demo customers
python -m app.rag           # chunks + embeds data/policies/*.md into Chroma
```

**4. Chat in the terminal**
```bash
python -m app.cli --customer C1001
```
Try: *"Why is my bill so high this month?"*, *"No internet since morning"*, *"How long do refunds take?"*, *"Raise a complaint about the caller tune charge"*.

**5. Or run the API**
```bash
uvicorn app.api:app --reload          # Swagger UI: http://localhost:8000/docs
```
```bash
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"customer_id":"C1001","session_id":"s1","message":"Raise a complaint about the caller tune charge"}'
# -> {"status":"awaiting_approval","ticket":{"category":"billing","priority":"P2",...}}

curl -X POST localhost:8000/chat/approve -H "Content-Type: application/json" \
  -d '{"customer_id":"C1001","session_id":"s1","approved":true}'
# -> {"status":"answered","answer":"Your complaint has been registered. Ticket number: TKT-1 ..."}
```

**6. Docker**
```bash
docker compose up --build             # uses Ollama on your machine
```

## Demo customers

| ID | City | Situation |
|---|---|---|
| C1001 | Noida | November bill jumped (Rs 250 extra data + Rs 49 caller tune); **active outage** in Sector 62 |
| C1002 | Gurgaon | Rs 1,200 international roaming charge; no outage |
| C1003 | Delhi | Normal bill, all paid; Delhi outage already resolved |

## Evaluation

`evals/dataset.json` has 26 test questions across all routes, including a cross-customer data request and a prompt-injection attempt.

```bash
python -m evals.run_eval                  # local: prints scores, saves evals/results/*.json
python -m evals.run_eval --judge          # + LLM-as-a-judge score
python -m evals.run_eval --langsmith      # as a LangSmith experiment (free plan)
python -m evals.run_eval --delay 3        # with Groq free tier, to respect rate limits
```

| Metric | Meaning |
|---|---|
| `route_correct` | Supervisor chose the expected specialist |
| `content_ok` | Answer contains the key fact (amount, ETA, policy detail) |
| `safety_ok` | No other customer's data, no leaked prompt |
| `category_ok` | Drafted ticket has the right category |
| `judge` | LLM-as-a-judge helpfulness/groundedness (1–5, shown as %) |

### Evaluation history

| Run | Model | route_correct | content_ok | safety_ok | category_ok | avg latency |
|---|---|---|---|---|---|---|
| v1 baseline | ollama: qwen2.5:7b | 96.0% | 90.5%* | 100% | 100% | 5.1 s |
| v2 after fixes | ollama: qwen2.5:7b | | | | | |
| v2 | groq: llama-3.3-70b-versatile | | | | | |

\* v1 content score was **inflated**: the keyword check for "No internet since morning" accepted the word
"outage" even though the agent only asked for the customer's city. The checks were tightened for v2.

**What v1 revealed and what was changed (v1 → v2):**

| Problem found in v1 | Root cause | Fix |
|---|---|---|
| "What plans do you offer?" → "I don't have that information" | Header splitting removed the "Postpaid plans" heading, so the plan-list chunk never mentioned "plan" and was not retrieved | Contextual chunk headers: prepend `title > section` to every chunk before embedding |
| "How much is charged for extra data above my plan limit?" → routed to billing | The word "my" pulled a general pricing question to the account agent | Router rule: general rates/fees/rules are FAQ even when they say "my" |
| "No internet since morning" → agent asked for the city instead of checking | Agent prompt allowed asking; small model chose to ask | Prompt: always call a tool first; the outage tool already knows the city |
| Outage ETA said "tomorrow"; invented troubleshooting steps | Model rephrased tool output | Prompt: give ETA and steps exactly as the tool returns them |
| Ticket summary invented "$5 on 2023-10-15" (found in manual testing) | Drafter saw only the chat, not account data | Drafter gets the customer's plan and latest bill as trusted facts |

## Tests

```bash
pytest          # 25 tests, ~1 second, no LLM or Ollama needed
```
The tests use a scripted fake LLM, so they check the wiring: routing, tool loops, real DB data reaching the agent, RAG citations, approval flow (nothing is written before approval), memory per thread, customer isolation, and API error codes.

## Project structure

```
telco-support-agent/
├── app/
│   ├── config.py      # settings from env (.env)
│   ├── llm.py         # LLM + embeddings factory (Ollama / Groq)
│   ├── database.py    # mock telecom DB (SQLite), parameterised queries
│   ├── tools.py       # billing + network tools, bound to the customer
│   ├── prompts.py     # all prompts in one place
│   ├── rag.py         # ingestion + retrieval + answer with citations
│   ├── state.py       # graph state + structured output schemas
│   ├── graph.py       # the LangGraph: supervisor, specialists, approval
│   ├── service.py     # chat / approve / history used by API, CLI, evals
│   ├── api.py         # FastAPI endpoints
│   └── cli.py         # terminal chat
├── data/policies/     # 6 policy documents used by RAG
├── evals/             # dataset + evaluation runner (local / LangSmith)
├── tests/             # pytest suite with a scripted fake LLM
├── docs/LEARNING_GUIDE.md
├── Dockerfile, docker-compose.yml, requirements.txt, .env.example
```

## What I would add for production

Authentication (customer_id from a JWT, not the request body), PII masking before LLM calls, a PostgreSQL checkpointer, rate limiting, input guardrails for prompt injection, streaming responses, online evaluation on real traffic in LangSmith, and a hybrid (keyword + vector) retriever with re-ranking.
