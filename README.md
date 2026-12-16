# 🤖 Agent Orchestration System

A production-grade **multi-agent orchestration system** built with **LangGraph**, featuring supervisor delegation, typed tool use, persistent memory (PostgreSQL + ChromaDB), human-in-the-loop escalation, and Celery/Redis async processing — with a Streamlit dashboard and FastAPI API.

## Why this is better than typical agent projects

| Feature | Typical single-agent demo | This system |
|---|---|---|
| Architecture | One agent does everything | Supervisor → 5 specialist agents |
| Memory | In-memory, lost on restart | PostgreSQL (structured) + ChromaDB (vector) with consolidation & expiration |
| Tool use | Ad-hoc function calling | Typed Pydantic schemas + JSON Schema export + audit trail |
| Human-in-the-loop | None or basic | Interrupt-based approval with edit/reject/resume |
| Review | Self-review (same model) | Cross-provider review (OpenAI specialist ↔ Anthropic reviewer) |
| Concurrency | Sequential | Parallel sub-task dispatch via LangGraph `Send` |
| Async | Blocking | Celery + Redis workers |
| Frontend | CLI only | Streamlit dashboard + FastAPI REST API |
| Testing | None | pytest suite with mock LLM |

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Streamlit UI / FastAPI                   │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│                  LangGraph StateGraph                       │
│  ┌─────────┐  ┌──────────┐  ┌─────────┐  ┌──────────┐     │
│  │ Supervisor │──▶│ Researcher │  │ Analyst │  │   Ops   │     │
│  │ (router)  │  │ (KB+mem)    │  │ (calc)   │  │ (actions)│     │
│  └────┬─────┘  └────┬─────┘  └────┬────┘  └────┬────┘     │
│       │             │           │           │              │
│       └─────────────┴───────────┴───────────┘              │
│                       ▼                                     │
│              ┌──────────┐   ┌──────────┐                   │
│              │  Writer  │   │ Reviewer │ (cross-provider)   │
│              └────┬─────┘   └────┬─────┘                   │
│                   │              │                          │
│              ┌────▼─────┐   ┌────▼─────┐                   │
│              │ Human HITL │◀──┤ Memory   │                   │
│              │ (interrupt)│   │ Extraction│                  │
│              └──────────┘   └──────────┘                   │
└─────────────────────────────────────────────────────────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
        PostgreSQL      ChromaDB          Redis + Celery
        (checkpoint +     (vector memory)   (async queue)
         audit trail)
```

## Quick Start

### 1. Clone & setup

```bash
cd agent-orchestration-system
cp .env.example .env
# Edit .env with your OpenAI and Anthropic API keys
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Start infrastructure (Docker)

```bash
docker-compose up -d
```

This starts PostgreSQL, Redis, and ChromaDB.

### 4. Run the Streamlit dashboard

```bash
streamlit run src/ui/streamlit_app.py
```

Open http://localhost:8501

### 5. Or run the FastAPI API

```bash
uvicorn src.api.app:app --reload --port 8000
```

Open http://localhost:8000/docs

### 6. Run a Celery worker (for async processing)

```bash
celery -A src.queue.celery_app worker --loglevel=info
```

## Example Usage

### Via Streamlit

1. Open the dashboard
2. Type: *"My name is Dana and I prefer concise answers. Order ORD-1042 arrived damaged — please refund $250 and email me at dana@example.com to confirm."*
3. The supervisor delegates to Researcher (refund policy), then Ops (lookup order + prepare refund)
4. **HITL pauses** — the refund is > $100, so it needs your approval
5. Approve or edit in the sidebar
6. After approval, Ops sends an email — **another HITL pause**
7. Approve → Writer drafts the final response → Reviewer validates → Done
8. Memories ("Dana prefers concise answers") are saved for next time

### Via FastAPI

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "thread-1", "user_id": "user-1", "message": "What is the refund policy?"}'
```

Then approve a pending action:

```bash
curl -X POST http://localhost:8000/chat/approve \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "thread-1", "approved": true}'
```

## Project Structure

```
agent-orchestration-system/
├── .env.example              # Configuration template
├── docker-compose.yml        # Postgres, Redis, Chroma
├── Dockerfile
├── requirements.txt
├── README.md
├── src/
│   ├── config.py             # Pydantic settings
│   ├── graph/
│   │   ├── state.py          # Typed AgentState schema
│   │   ├── build.py          # LangGraph assembly
│   │   └── nodes.py          # Graph nodes (supervisor, workers, HITL, etc.)
│   ├── agents/
│   │   ├── base.py           # LLM provider abstraction (OpenAI + Anthropic)
│   │   ├── supervisor.py     # Supervisor + cross-provider reviewer
│   │   ├── researcher.py     # KB search + memory recall
│   │   ├── analyst.py        # Safe AST calculator
│   │   ├── ops.py            # Orders, tickets, refunds, emails
│   │   └── writer.py         # Final response synthesis
│   ├── tools/
│   │   ├── registry.py       # Typed tool registry + JSON Schema export
│   │   ├── knowledge_base.py
│   │   ├── calculator.py     # Safe eval-free calculator
│   │   ├── order.py          # Mock order database
│   │   ├── ticket.py         # Ticket management
│   │   ├── refund.py         # HITL-gated refunds
│   │   ├── email.py          # HITL-gated email
│   │   └── memory_tools.py   # Save/recall memories
│   ├── memory/
│   │   ├── postgres_memory.py # Structured memory + audit trail
│   │   └── chroma_memory.py   # Vector semantic memory
│   ├── queue/
│   │   ├── celery_app.py     # Celery configuration
│   │   └── tasks.py          # Async agent + maintenance tasks
│   ├── api/
│   │   └── app.py            # FastAPI REST API
│   └── ui/
│       └── streamlit_app.py  # Streamlit dashboard
├── data/
│   └── knowledge_base.json   # Sample KB articles
└── tests/
    ├── test_graph.py
    ├── test_tools.py
    └── test_memory.py
```

## Key Design Decisions

### Cross-Provider Review
The Reviewer runs on **Anthropic** while specialists run on **OpenAI** (configurable). This prevents a shared provider blind spot from rubber-stamping its own output — a real production concern.

### Human-in-the-Loop
Uses LangGraph's `interrupt()` to pause execution before risky actions (refunds > $100, all emails). The full state is checkpointed, so the system can survive restarts while waiting for a human decision.

### Memory Architecture
- **PostgreSQL** is the source of truth for structured memory, deduplicated by content hash per user
- **ChromaDB** indexes embeddings for semantic recall
- Importance scoring with exponential decay keeps memory relevant
- Consolidation merges near-duplicates; expiration removes stale episodes

### Audit Trail
Every tool call is logged to PostgreSQL with arguments, result, errors, and human approval status — essential for debugging and compliance.

## Testing

```bash
pytest tests/ -v
```

Tests use a mock LLM so no API keys are required.

## Roadmap

- [ ] React frontend (currently Streamlit + FastAPI)
- [ ] LangSmith tracing integration
- [ ] Slack/Email notifications for HITL
- [ ] Multi-tenant support
- [ ] MCP tool integration
- [ ] Graph visualisation in the dashboard

## License

MIT