"""Refund tool — gated behind human-in-the-loop for amounts above threshold."""

from __future__ import annotations

from typing import Any

from src.config import settings
from src.tools.registry import ToolResult, register_tool


@register_tool(
    name="issue_refund",
    description="Issue a refund for an order. Amounts above the auto-approve limit require human approval.",
    input_schema={
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "Order ID to refund",
            },
            "amount": {
                "type": "number",
                "description": "Refund amount in USD",
            },
            "reason": {
                "type": "string",
                "description": "Reason for the refund",
            },
        },
        "required": ["order_id", "amount", "reason"],
    },
    requires_human_approval=True,
    approval_threshold=settings.refund_auto_approve_limit,
)
def refund_tool(order_id: str, amount: float, reason: str) -> ToolResult:
    from src.tools.order import ORDERS

    order = ORDERS.get(order_id.upper())
    if not order:
        return ToolResult(success=False, error=f"Order {order_id} not found")

    if order["status"] not in ("delivered", "shipped"):
        return ToolResult(
            success=False,
            error=f"Cannot refund order in status '{order['status']}'",
        )

    if amount > order["total"]:
        return ToolResult(
            success=False,
            error=f"Refund amount ${amount} exceeds order total ${order['total']}",
        )

    requires_approval = amount > settings.refund_auto_approve_limit

    return ToolResult(
        success=True,
        output={
            "refund_id": f"RFN-{order_id}-{abs(hash(reason)) % 10000:04d}",
            "order_id": order_id.upper(),
            "amount": amount,
            "reason": reason,
            "status": "pending_approval" if requires_approval else "approved",
            "auto_approved": not requires_approval,
        },
        requires_human_approval=requires_approval,
        approval_context={
            "tool": "issue_refund",
            "amount": amount,
            "threshold": settings.refund_auto_approve_limit,
            "order_id": order_id,
            "reason": reason,
        },
    )