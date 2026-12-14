# Learning Guide: how this project works, step by step

This guide explains **what** each part does, **why** it is built that way, and **how** it works inside.
Read it alongside the code. Every file in `app/` also starts with a "WHAT / WHY / HOW" comment.

Recommended order: read sections 1–9 once, then sections 10–11, which follow two real requests through the whole system.

---

## 0. The big idea in one minute

A customer writes a message. We need to:

1. **Decide who should handle it** (billing? network? general policy? complaint?). This is the **supervisor**.
2. **Let a specialist do the work**, using tools to read real data or documents. These are the **specialist agents**.
3. **Ask a human before changing anything** (creating a ticket). This is **human-in-the-loop**.
4. **Remember the conversation** across messages. This is the **checkpointer**.
5. **See and measure what happened.** This is **LangSmith tracing + evaluation**.

LangGraph is the framework that connects these steps as a **graph**: boxes (**nodes**) connected by arrows (**edges**), with a shared **state** passed along.

Key words used below:

| Word | Meaning |
|---|---|
| **Node** | A Python function: takes the state, returns the parts of the state it changed |
| **Edge** | "After node A, run node B" |
| **Conditional edge** | "After node A, run a function that decides which node is next" |
| **State** | A typed dict that every node reads and updates |
| **Reducer** | The rule for merging a node's update into the state (append vs overwrite) |
| **Tool** | A Python function the LLM can ask us to run |
| **ReAct agent** | An LLM in a loop: think → call a tool → read the result → repeat → answer |
| **Checkpointer** | Saves the state after every node, per conversation (`thread_id`) |
| **interrupt()** | Pauses the graph and waits for a human's answer |

---

## 1. Settings and the LLM factory (`config.py`, `llm.py`)

**What:** all settings come from environment variables (or `.env`), and `get_llm()` returns the chat model.

**Why:** the client might use Ollama today and Azure OpenAI tomorrow. Only `llm.py` knows the vendor. Everything else calls `get_llm()`.

**How:** `init_chat_model("ollama:qwen2.5:7b")` returns a LangChain chat model. Every provider's model has the same three methods we use:

```python
llm.invoke(messages)                     # -> AIMessage (text or tool calls)
llm.bind_tools(tools)                    # -> model that knows these tools exist
llm.with_structured_output(MySchema)     # -> model that returns a MySchema object
```

Because all providers share this interface, switching provider is one line in `.env`.

---

## 2. The mock database (`database.py`)

**What:** SQLite tables for customers, bills, usage, outages and tickets, with 3 demo customers.

**Why:** agents are only useful when they act on real data. A real telco has billing, network-monitoring and ticketing systems. We simulate them with one free file.

**How (the important part):** every query is **fixed and parameterised**:

```python
conn.execute("SELECT * FROM bills WHERE customer_id = ? ORDER BY month DESC LIMIT ?",
             (customer_id, limit))
```

The `?` placeholders mean user text is always treated as **data**, never as SQL. The test `test_sql_injection_text_is_just_data` proves it. The LLM never writes SQL. It only chooses which function to call.

---

## 3. Tools and how tool calling really works (`tools.py`)

**What:** small functions decorated with `@tool`, e.g. `get_current_bill()` and `check_my_area_outages()`.

**How a tool call happens, step by step:**

1. `@tool` turns the function into a schema built from its **name, docstring and type hints**:
   ```json
   {"name": "get_bill_history",
    "description": "Get the last N bills (default 3). Use this to COMPARE bills...",
    "parameters": {"months": {"type": "integer", "default": 3}}}
   ```
2. The schema is sent to the LLM along with the conversation.
3. Instead of text, the LLM replies with a **tool call**:
   `AIMessage(tool_calls=[{"name": "get_bill_history", "args": {"months": 2}}])`
4. LangGraph runs the Python function and adds the result as a `ToolMessage`.
5. The LLM is called again, now seeing the result. It either calls another tool or writes the answer.

**So the docstring is part of the prompt.** Write it for the LLM: say *when* to use the tool.

**Why `customer_id` is not a tool argument (security):**

```python
def make_billing_tools(customer_id):
    @tool
    def get_current_bill() -> str:
        bills = db.get_bills(customer_id, limit=1)   # customer_id comes from OUR code
        ...
```

The tools are created per request with the logged-in customer's ID "baked in" (a Python closure). If a user types *"show me the bill of C1002"*, the agent has no tool that accepts another ID. This is safer than telling the LLM "please don't", because it doesn't rely on the LLM obeying.

**Why each agent gets few tools:** an LLM choosing between 3–4 tools makes far fewer mistakes than one choosing between 15. This is the main reason to split work across specialists.

---

## 4. RAG: answering from documents (`rag.py`)

**What:** policy questions ("How long do refunds take?") are answered from `data/policies/*.md`.

**Why:** the LLM does not know TelcoOne's policies and would guess. RAG gives it the right text and tells it to answer **only** from that text.

**Ingestion (`python -m app.rag`, run once):**

```
6 markdown files
  → MarkdownHeaderTextSplitter: split at "#" and "##" headings
        (each chunk belongs to ONE section and remembers its title/section)
  → RecursiveCharacterTextSplitter: chunks of ≤600 chars, 100-char overlap
        (overlap keeps a sentence that crosses a boundary in both chunks)
  → OllamaEmbeddings (nomic-embed-text): each chunk → a vector of numbers
  → Chroma: stores vector + text + metadata (source file, section)
```

Chunk IDs are stable (`file-index`), and the collection is reset first, so re-running ingest never creates duplicates.

**Query (every FAQ question):**

```
question → same embedding model → vector
  → Chroma finds the 4 nearest chunk vectors (cosine similarity)
  → prompt = rules + numbered context [1] [2] [3] [4] + question
  → LLM answers and cites [n]; we return the source file names too
```

**Why the FAQ "agent" is a chain, not a ReAct agent:** the steps never change (retrieve, then answer). Letting an LLM decide would add cost, latency and randomness for no benefit. A good interview line: *"I use agents only where the path depends on the input."*

**Why the prompt says "If the context does not contain the answer, say you don't have it":** this is the simplest defence against hallucination. The eval question *"Can I get a 5G phone for free?"* checks that the bot refuses to invent an answer.

---

## 5. The state (`state.py`)

```python
class SupportState(MessagesState):      # gives us: messages (with add_messages reducer)
    customer_id: str
    route: Route | None
    sources: list[str]
    ticket_draft: dict | None
    ticket_id: int | None
```

**How updates merge:**
- A node returns only what it changed, e.g. `{"route": "billing"}`.
- `messages` uses the **add_messages reducer**: returning `{"messages": [msg]}` **appends**.
- All other keys **overwrite**.

The supervisor resets `sources`, `ticket_draft` and `ticket_id` at the start of each turn, so nothing from the previous turn leaks into the new one.

---

## 6. The supervisor: routing with structured output (`graph.py`)

```python
router = llm.with_structured_output(RouteDecision)
decision = router.invoke([SystemMessage(SUPERVISOR_PROMPT), *recent_messages(state)])
# decision.route is guaranteed to be "billing" | "network" | "faq" | "ticket"
```

**Why structured output:** if the router answered in free text ("I think this is about billing..."), we would have to parse it, and that breaks easily. With a Pydantic schema containing a `Literal`, the model is forced into JSON that matches the schema, and Pydantic rejects anything else.

**Why a fallback:** small local models sometimes return broken JSON. Then we route to `faq`, which only reads documents. A routing failure should never trigger a risky action.

**Then the conditional edge:**

```python
g.add_conditional_edges("supervisor", pick_route, ["billing", "network", "faq", "draft_ticket"])
```

LangGraph calls `pick_route(state)` and runs the node whose name it returns.

**Why only the last 10 messages:** long histories cost tokens and slow the model, and old messages rarely matter for routing.

---

## 7. Specialist agents: the ReAct loop (`graph.py` → `run_specialist`)

```python
agent = create_agent(llm, tools, system_prompt=BILLING_AGENT_PROMPT, name="billing_agent")
result = agent.invoke({"messages": recent_messages(state)},
                      {"recursion_limit": 10})
```

**What `create_agent` builds:** a small graph of its own:

```
   ┌──────────────┐  has tool_calls?  ┌─────────┐
──►│ model (LLM)  │ ────── yes ──────►│  tools  │
   └──────────────┘ ◄─────────────────└─────────┘
          │ no tool calls
          ▼
         END (final answer)
```

So **our graph contains other graphs**: the billing node runs a whole ReAct agent inside it.

**`recursion_limit=10`** stops an agent that keeps calling tools forever (a real risk with small models). If it's hit, an error is raised, and the API returns 502 with a friendly message instead of hanging.

**Why we return only the final answer to the main state:** the inner tool calls and JSON results are noisy. Keeping only user messages and final answers in the main history keeps later prompts short. You still see every inner step in LangSmith.

---

## 8. Human-in-the-loop: the ticket flow (`graph.py`)

Three nodes, on purpose:

| Node | Does | Side effects |
|---|---|---|
| `draft_ticket` | LLM fills `TicketDraft(category, priority, summary)` | none |
| `human_approval` | `answer = interrupt({...ticket...})` → pause | none |
| `create_ticket` | `db.create_ticket(...)` | **the only write** |

**How `interrupt()` works, exactly:**

1. `human_approval` calls `interrupt(payload)`.
2. LangGraph saves the full state through the checkpointer and **stops**.
   `graph.invoke(...)` returns early, with `result["__interrupt__"]` containing `payload`.
3. The API returns `status: "awaiting_approval"` and the draft to the user.
4. Later (seconds, or days, even after a server restart, because the state is on disk) the user approves:
   `graph.invoke(Command(resume={"approved": True}), config)`
5. LangGraph loads the saved state and **re-runs `human_approval` from the top**. This time `interrupt()` returns the user's answer instead of pausing.
6. The node returns `Command(goto="create_ticket")` or `Command(goto=END)`.

**Why the write is in a separate node:** because of step 5, a node with an `interrupt()` runs **twice**. If `human_approval` wrote to the database before the interrupt, the ticket would be created twice. Rule: *no side effects before an interrupt in the same node.*

**Why approval only for tickets:** reading data is safe and should be fast. Approval is for actions that change something or contact someone.

---

## 9. Memory: checkpointer and thread_id (`graph.py`, `service.py`)

```python
config = {"configurable": {"thread_id": "C1001:chat-1"}}
graph.invoke({"messages": [HumanMessage("...")], "customer_id": "C1001"}, config)
```

- The checkpointer (`SqliteSaver`) writes the state to `data/checkpoints.db` after every node.
- Calling again with the **same thread_id** loads that state first, so the agent remembers earlier messages.
- We prefix the thread_id with the customer_id, so one customer can never load another's conversation (tested in `test_memory_across_turns_and_isolation`).
- Production would use `PostgresSaver`. The code is the same, only the class changes.

---

## 10. Follow a request: "Why is my bill so high this month?" (customer C1001)

1. **API** `POST /chat` → validates the body with Pydantic → checks the customer exists → `service.chat(...)`.
2. **Service** builds `thread_id = "C1001:s1"`, checks no ticket is waiting, calls `graph.invoke`.
3. **Checkpointer** loads earlier messages for this thread (if any) and appends the new `HumanMessage`.
4. **supervisor** → router LLM returns `RouteDecision(route="billing", reason="asks about own bill")`.
5. **Conditional edge** → `billing` node.
6. **billing** node creates the tools for C1001 and runs the ReAct agent:
   - LLM call 1 → tool call `get_bill_history(months=2)`
   - Tool runs SQL → returns October (Rs 706.82) and November (Rs 1,059.64) bills as JSON
   - LLM call 2 → sees `extra_data: 250` → tool call `get_data_usage()`
   - Tool → `data_gb: 55, data_limit_gb: 45`
   - LLM call 3 → final answer: *"Your November bill is Rs 1,059.64 vs Rs 706.82 in October. You used 55 GB on a 45 GB plan, so 10 GB extra was charged Rs 250, and a caller tune added Rs 49, plus GST..."*
7. The final `AIMessage` is appended to the main state → edge to `END`.
8. **Checkpointer** saves the state. **Service** returns `{"status": "answered", "route": "billing", "answer": ...}`.
9. **LangSmith** shows the whole tree: supervisor → billing → 3 LLM calls + 2 tool calls, with tokens and latency for each.

## 11. Follow a request: "Raise a complaint about the caller tune charge"

1. supervisor → `route="ticket"` → `draft_ticket`
2. Drafter LLM → `TicketDraft(category="billing", priority="P2", summary="Customer disputes Rs 49 caller tune...")`
3. `human_approval` → `interrupt()` → **graph pauses**, state saved
4. API → `{"status": "awaiting_approval", "ticket": {...}}`. Nothing has been written to the DB yet.
5. If the user sends another chat message now → **409**: answer the approval first.
6. User → `POST /chat/approve {"approved": true}` → `Command(resume=...)`
7. `human_approval` re-runs, `interrupt()` returns `{"approved": true}` → `Command(goto="create_ticket")`
8. `create_ticket` → INSERT → *"Ticket number: TKT-1 ... resolution within 24 hours"*

---

## 12. LangSmith tracing

Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env`. That's all. LangChain and LangGraph send traces automatically. No code changes.

In each trace you can see the router's decision and its `reason`, which tools were called with which arguments, the exact prompt sent to the LLM (including the retrieved RAG chunks), tokens, latency and errors.

**How to use it to debug:** when an answer is wrong, open the trace and ask:
1. Did the router pick the right specialist? If not, fix the supervisor prompt.
2. Did the agent call the right tool? If not, fix the tool docstring or the agent prompt.
3. For FAQ: were the right chunks retrieved? If not, it's a **retrieval** problem (chunking, k, embeddings). If they were but the answer is still wrong, it's a **generation** problem (prompt, model).

---

## 13. Evaluation: turning "it seems fine" into numbers

`evals/dataset.json` has 26 questions with expected route and key facts. `python -m evals.run_eval` runs them all and scores each one (see the README for the metrics).

**The improvement loop (this is what interviewers want to hear):**

1. Run the eval and note the scores, e.g. `route_correct 84%`.
2. Look at the failures, then open their LangSmith traces.
3. Change **one thing**: the router prompt, a tool docstring, the model, chunk size, or `k`.
4. Re-run and compare. Keep the change only if the numbers improve.
5. With `--langsmith`, each run is an "experiment", and the UI compares them side by side.

The eval rejects every drafted ticket, so it never writes data.

---

## 14. Tests with a fake LLM (`tests/`)

`ScriptedLLM` returns pre-written replies and tool calls. That makes the tests fast (~1 s), free and deterministic. They test **our code**, not the model: correct routing, the tool loop seeing real DB data, RAG citations, nothing written before approval, a rejected ticket never created, memory per thread, customer isolation, HTTP codes.

Model **quality** is measured by evals (section 13). Code **correctness** is checked by tests. You need both.

---

## 15. Make it yours (do at least one before interviews)

Building one of these yourself makes the project genuinely yours, and gives you a real story to tell:

1. **Plan-change agent with approval:** a new specialist that can *upgrade a plan*. It's a write action, so reuse the interrupt pattern.
2. **Hybrid search:** add BM25 keyword search alongside vectors (e.g. `EnsembleRetriever`), then measure `content_ok` before and after.
3. **Streaming:** stream the answer token by token with `graph.stream(..., stream_mode="messages")` and a FastAPI `StreamingResponse`.
4. **Postgres:** swap `SqliteSaver` for `PostgresSaver` and Chroma for pgvector, and add a Postgres container to docker-compose.
5. **Guardrail node:** a cheap check before the supervisor that blocks abusive or prompt-injection messages.

---

## 16. Interview cheat sheet

**2-minute explanation:**
> "I built a multi-agent customer-support assistant for a telecom scenario using LangGraph. A supervisor uses structured output to route each message to one of four specialists: billing and network are ReAct agents with read-only tools on a database; FAQ is a RAG chain over policy documents with citations; and the ticket flow drafts a complaint and pauses with `interrupt()` for human approval before writing anything. Tools are bound to the logged-in customer, so the LLM can't access other customers' data, and it never writes SQL. Conversation memory is a checkpointer keyed by thread ID. I trace everything in LangSmith and run a 26-question evaluation set measuring routing accuracy, answer correctness and safety. I used it to compare models and prompts. It's served with FastAPI and Docker, and it runs entirely on free models through Ollama or Groq."

**Questions you should be ready for:**
- Why a supervisor instead of one agent? → Focused prompts, fewer tools per agent, easier to test and evaluate each part.
- What happens if the router returns bad JSON? → Fallback to the read-only FAQ route. Show the test.
- Why is the write in a separate node from the interrupt? → The interrupt node re-runs on resume (section 8).
- How do you stop an agent looping? → `recursion_limit`, plus a 502 response with a friendly message.
- How do you know it works? → The eval numbers (fill in the README table), plus LangSmith traces of failures you fixed.
- What would you change for production? → The README's last section.
