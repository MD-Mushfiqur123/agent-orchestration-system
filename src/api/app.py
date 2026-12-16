"""FastAPI application — REST API for the Agent Orchestration System.

Endpoints:
- POST /chat          — Submit a message to the agent system
- POST /chat/approve  — Approve/reject a pending human-in-the-loop action
- GET  /history/{thread_id}  — Get conversation history
- GET  /memory/users/{user_id} — Get user memories
- DELETE /memory/users/{user_id} — Right to forget
- GET  /audit/{thread_id} — Get tool call audit trail
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langgraph.types import Command
from pydantic import BaseModel
from typing import Any

from src.graph.build import build_graph
from src.graph.state import AgentState
from src.memory import PostgresMemory, ChromaMemory

app = FastAPI(title="Agent Orchestration API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pg = PostgresMemory()
chroma = ChromaMemory()
graph = build_graph()


# ---------------------------------------------------------------------------
# Request/Response models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    thread_id: str
    user_id: str
    message: str
    max_delegations: int = 10


class ChatResponse(BaseModel):
    status: str
    thread_id: str
    final_answer: str | None = None
    hitl_required: bool = False
    hitl_tool_call: dict[str, Any] | None = None
    latency_ms: int = 0


class ApprovalRequest(BaseModel):
    thread_id: str
    approved: bool
    feedback: str | None = None
    edited_arguments: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tool_call_to_dict(tc: Any) -> dict[str, Any]:
    """Convert a ToolCallRecord (Pydantic model or dict) to a plain dict."""
    if hasattr(tc, "model_dump"):
        return tc.model_dump()
    if isinstance(tc, dict):
        return dict(tc)
    return {"tool_name": str(tc), "arguments": {}}


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Submit a message to the multi-agent system."""
    try:
        config = {
            "configurable": {"thread_id": request.thread_id},
            "recursion_limit": 50,
        }

        initial_state = AgentState(
            thread_id=request.thread_id,
            user_id=request.user_id,
            current_input=request.message,
            max_delegations=request.max_delegations,
            messages=[{"role": "human", "content": request.message}],
        )

        result = graph.invoke(initial_state.model_dump(), config=config)

        # Normalize result to dict (may be Pydantic model or dict)
        if hasattr(result, "model_dump"):
            result = result.model_dump()

        hitl_tool_call = None
        if result.get("hitl_tool_call"):
            hitl_tool_call = _tool_call_to_dict(result["hitl_tool_call"])

        pg.save_task_state(
            thread_id=request.thread_id,
            user_id=request.user_id,
            state_json=result,
            status=result.get("status", "completed"),
        )

        return ChatResponse(
            status=result.get("status", "completed"),
            thread_id=request.thread_id,
            final_answer=result.get("final_answer"),
            hitl_required=result.get("hitl_required", False),
            hitl_tool_call=hitl_tool_call,
            latency_ms=result.get("latency_ms", 0),
        )

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/chat/approve")
async def approve(request: ApprovalRequest) -> dict[str, Any]:
    """Approve or reject a pending human-in-the-loop action.

    Uses LangGraph Command(resume=...) to resume execution after an interrupt.
    """
    try:
        config = {"configurable": {"thread_id": request.thread_id}}

        resume_data = {
            "approved": request.approved,
            "feedback": request.feedback or "",
            "edited_arguments": request.edited_arguments,
        }

        result = graph.invoke(Command(resume=resume_data), config=config)

        # Normalize result
        if hasattr(result, "model_dump"):
            result = result.model_dump()

        return {
            "status": "success",
            "thread_id": request.thread_id,
            "approved": request.approved,
            "graph_status": result.get("status"),
            "final_answer": result.get("final_answer"),
        }

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/history/{thread_id}")
async def history(thread_id: str) -> dict[str, Any]:
    """Get conversation history for a thread."""
    state = pg.load_task_state(thread_id)
    if not state:
        raise HTTPException(status_code=404, detail="Thread not found")
    return state


@app.get("/memory/users/{user_id}")
async def user_memories(user_id: str) -> list[dict[str, Any]]:
    """Get all memories for a user."""
    pg_memories = pg.get_user_memories(user_id)
    chroma_memories = chroma.get_all_for_user(user_id)
    return {
        "postgres": [
            {
                "id": m.id,
                "content": m.content,
                "type": m.memory_type,
                "importance": m.importance_score,
                "access_count": m.access_count,
            }
            for m in pg_memories
        ],
        "chroma": chroma_memories,
    }


@app.delete("/memory/users/{user_id}")
async def forget_user(user_id: str) -> dict[str, Any]:
    """Right to forget: purge all memories for a user."""
    deleted_chroma = chroma.reset_user(user_id)
    return {
        "status": "success",
        "user_id": user_id,
        "chroma_deleted": deleted_chroma,
    }


@app.get("/audit/{thread_id}")
async def audit_trail(thread_id: str) -> list[dict[str, Any]]:
    """Get tool call audit trail for a thread."""
    return pg.get_audit_trail(thread_id)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "healthy"}