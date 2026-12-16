"""Support ticket management tool."""

from __future__ import annotations

import uuid
from typing import Any

from src.tools.registry import ToolResult, register_tool

# Mock ticket store
TICKETS: dict[str, dict[str, Any]] = {}


@register_tool(
    name="create_ticket",
    description="Create a support ticket for escalation or tracking.",
    input_schema={
        "type": "object",
        "properties": {
            "user_id": {"type": "string", "description": "User ID"},
            "subject": {"type": "string", "description": "Ticket subject"},
            "description": {"type": "string", "description": "Ticket description"},
            "priority": {
                "type": "string",
                "description": "Priority level (low, medium, high, urgent)",
                "default": "medium",
            },
        },
        "required": ["user_id", "subject", "description"],
    },
)
def create_ticket_tool(
    user_id: str, subject: str, description: str, priority: str = "medium"
) -> ToolResult:
    ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
    TICKETS[ticket_id] = {
        "ticket_id": ticket_id,
        "user_id": user_id,
        "subject": subject,
        "description": description,
        "priority": priority,
        "status": "open",
        "created_at": "2024-11-20T10:00:00Z",
    }
    return ToolResult(success=True, output=TICKETS[ticket_id])


@register_tool(
    name="lookup_ticket",
    description="Look up a ticket by ticket ID.",
    input_schema={
        "type": "object",
        "properties": {
            "ticket_id": {"type": "string", "description": "Ticket ID (e.g. TKT-ABCD1234)"},
        },
        "required": ["ticket_id"],
    },
)
def lookup_ticket_tool(ticket_id: str) -> ToolResult:
    ticket = TICKETS.get(ticket_id.upper())
    if not ticket:
        return ToolResult(success=False, error=f"Ticket {ticket_id} not found")
    return ToolResult(success=True, output=ticket)