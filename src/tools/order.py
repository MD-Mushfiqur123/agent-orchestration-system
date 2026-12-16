"""Order lookup tool (mock database)."""

from __future__ import annotations

from typing import Any

from src.tools.registry import ToolResult, register_tool

# Mock order database
ORDERS: dict[str, dict[str, Any]] = {
    "ORD-1001": {
        "order_id": "ORD-1001",
        "customer_email": "asha@example.com",
        "status": "delivered",
        "total": 89.99,
        "items": [{"name": "Wireless Mouse", "qty": 1, "price": 89.99}],
        "delivery_date": "2024-11-15",
    },
    "ORD-1002": {
        "order_id": "ORD-1002",
        "customer_email": "ravi@example.com",
        "status": "shipped",
        "total": 249.50,
        "items": [{"name": "Mechanical Keyboard", "qty": 1, "price": 249.50}],
        "delivery_date": "2024-11-20",
    },
    "ORD-1003": {
        "order_id": "ORD-1003",
        "customer_email": "meera@example.com",
        "status": "processing",
        "total": 15.00,
        "items": [{"name": "USB-C Cable", "qty": 3, "price": 5.00}],
        "delivery_date": None,
    },
    "ORD-1042": {
        "order_id": "ORD-1042",
        "customer_email": "dana@example.com",
        "status": "delivered",
        "total": 250.00,
        "items": [{"name": "Noise-Cancelling Headphones", "qty": 1, "price": 250.00}],
        "delivery_date": "2024-11-10",
    },
}


@register_tool(
    name="lookup_order",
    description="Look up an order by order ID. Returns status, items, total, and delivery info.",
    input_schema={
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "Order ID (e.g. ORD-1001)",
            },
        },
        "required": ["order_id"],
    },
)
def order_lookup_tool(order_id: str) -> ToolResult:
    order = ORDERS.get(order_id.upper())
    if not order:
        return ToolResult(success=False, error=f"Order {order_id} not found")
    return ToolResult(success=True, output=order)