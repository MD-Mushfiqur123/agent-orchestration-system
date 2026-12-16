"""Safe AST-based calculator (no eval)."""

from __future__ import annotations

import ast
import operator as op
from typing import Any

from src.tools.registry import ToolResult, register_tool

# Supported binary operators
_BINOPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.Mod: op.mod,
    ast.FloorDiv: op.floordiv,
}
# Supported unary operators
_UNARYOPS = {
    ast.UAdd: op.pos,
    ast.USub: op.neg,
}


def _eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):  # Python 3.8+
        return node.value
    if isinstance(node, ast.Num):  # legacy
        return node.n
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        return _BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand)
        return _UNARYOPS[type(node.op)](operand)
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


@register_tool(
    name="calculate",
    description="Safely evaluate a mathematical expression. Supports +, -, *, /, //, %, ** and parentheses.",
    input_schema={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "Mathematical expression to evaluate (e.g. '250 * 0.15')",
            },
        },
        "required": ["expression"],
    },
)
def calculator_tool(expression: str) -> ToolResult:
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree)
        return ToolResult(success=True, output=result)
    except Exception as exc:  # noqa: BLE001
        return ToolResult(success=False, error=f"Calculation error: {exc}")