"""Outbound email tool — requires human approval before sending."""

from __future__ import annotations

from typing import Any

from src.tools.registry import ToolResult, register_tool


@register_tool(
    name="send_email",
    description="Send an email to a customer. Requires human approval before sending.",
    input_schema={
        "type": "object",
        "properties": {
            "to_email": {
                "type": "string",
                "description": "Recipient email address",
            },
            "subject": {
                "type": "string",
                "description": "Email subject line",
            },
            "body": {
                "type": "string",
                "description": "Email body content",
            },
        },
        "required": ["to_email", "subject", "body"],
    },
    requires_human_approval=True,
)
def send_email_tool(to_email: str, subject: str, body: str) -> ToolResult:
    # Mock email sending
    return ToolResult(
        success=True,
        output={
            "email_id": f"EML-{abs(hash(to_email + subject)) % 10000:04d}",
            "to": to_email,
            "subject": subject,
            "status": "pending_approval",
            "preview": body[:100] + "..." if len(body) > 100 else body,
        },
        requires_human_approval=True,
        approval_context={
            "tool": "send_email",
            "to_email": to_email,
            "subject": subject,
            "body_preview": body[:200],
        },
    )