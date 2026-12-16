"""Typed state schemas for the multi-agent LangGraph."""

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolCallRecord(BaseModel):
    """Record of a single tool invocation for audit trail."""

    tool_name: str
    arguments: dict[str, Any]
    result: str | None = None
    error: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    approved_by_human: bool = False
    human_feedback: str | None = None


class AgentMemory(BaseModel):
    """Long-term memory entry for a user."""

    id: str | None = None
    user_id: str
    content: str
    memory_type: Literal["fact", "preference", "episode"] = "fact"
    importance_score: float = 1.0
    access_count: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_accessed_at: datetime | None = None
    embedding_id: str | None = None


class Subtask(BaseModel):
    """A delegated subtask assigned to a specialist agent."""

    id: str
    agent: Literal["researcher", "analyst", "ops", "writer"]
    description: str
    depends_on: list[str] = Field(default_factory=list)
    status: Literal["pending", "in_progress", "completed", "failed"] = "pending"
    result: str | None = None
    error: str | None = None
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    revision_count: int = 0
    confidence: float | None = None


class AgentState(BaseModel):
    """Complete state flowing through the LangGraph orchestration."""

    # Conversation
    thread_id: str
    user_id: str
    messages: list[dict[str, str]] = Field(default_factory=list)
    current_input: str = ""

    # Routing & delegation
    next_agent: str | None = None
    delegation_count: int = 0
    max_delegations: int = 10

    # Subtasks (parallel dispatch)
    plan: list[Subtask] = Field(default_factory=list)
    completed_subtasks: list[Subtask] = Field(default_factory=list)
    failed_subtasks: list[Subtask] = Field(default_factory=list)

    # Memory
    recalled_memories: list[AgentMemory] = Field(default_factory=list)
    new_memories: list[AgentMemory] = Field(default_factory=list)

    # Tool audit trail
    tool_call_history: list[ToolCallRecord] = Field(default_factory=list)

    # Human-in-the-loop
    hitl_required: bool = False
    hitl_tool_call: ToolCallRecord | None = None
    hitl_approved: bool | None = None
    hitl_feedback: str | None = None
    hitl_thread_id: str | None = None

    # Review
    review_required: bool = False
    review_verdict: Literal["accept", "revise", "reject"] | None = None
    review_feedback: str | None = None
    revision_cycle: int = 0
    max_revision_cycles: int = 2

    # Final output
    final_answer: str | None = None
    confidence_score: float | None = None
    token_usage: dict[str, int] = Field(default_factory=dict)
    latency_ms: int = 0

    # Control
    status: Literal["running", "waiting_for_human", "completed", "failed"] = "running"
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))