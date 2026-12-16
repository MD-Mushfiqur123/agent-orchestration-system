"""Memory save and recall tools for agents."""

from __future__ import annotations

from typing import Any

from src.tools.registry import ToolResult, register_tool


@register_tool(
    name="save_memory",
    description="Save a fact or preference about the user to long-term memory.",
    input_schema={
        "type": "object",
        "properties": {
            "user_id": {
                "type": "string",
                "description": "User ID",
            },
            "content": {
                "type": "string",
                "description": "Memory content to save",
            },
            "memory_type": {
                "type": "string",
                "description": "Type: fact, preference, or episode",
                "default": "fact",
            },
        },
        "required": ["user_id", "content"],
    },
)
def save_memory_tool(user_id: str, content: str, memory_type: str = "fact") -> ToolResult:
    # The actual persistence happens in the agent node (has access to PostgresMemory)
    # This tool returns a confirmation that the agent should persist
    return ToolResult(
        success=True,
        output={
            "action": "save_memory",
            "user_id": user_id,
            "content": content,
            "memory_type": memory_type,
            "status": "queued",
        },
    )


@register_tool(
    name="recall_memory",
    description="Recall relevant memories about the user before planning.",
    input_schema={
        "type": "object",
        "properties": {
            "user_id": {
                "type": "string",
                "description": "User ID",
            },
            "query": {
                "type": "string",
                "description": "Optional semantic query to guide recall",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum memories to recall",
                "default": 5,
            },
        },
        "required": ["user_id"],
    },
)
def recall_memory_tool(user_id: str, query: str | None = None, limit: int = 5) -> ToolResult:
    return ToolResult(
        success=True,
        output={
            "action": "recall_memory",
            "user_id": user_id,
            "query": query,
            "limit": limit,
            "status": "queued",
        },
    )