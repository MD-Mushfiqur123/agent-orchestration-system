"""Tool registry with typed Pydantic schemas and JSON Schema export."""

from __future__ import annotations

from typing import Any, Callable

from pydantic import BaseModel


class ToolResult(BaseModel):
    """Result of a tool execution."""

    success: bool
    output: Any = None
    error: str | None = None
    requires_human_approval: bool = False
    approval_context: dict[str, Any] | None = None


class ToolDefinition(BaseModel):
    """Typed definition of a callable tool."""

    name: str
    description: str
    input_schema: dict[str, Any]  # JSON Schema
    func: Callable
    requires_human_approval: bool = False
    approval_threshold: float | None = None  # e.g. dollar amount for refunds


class ToolRegistry:
    """Registry that manages tool definitions and execution."""

    def __init__(self):
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, definition: ToolDefinition) -> None:
        self._tools[definition.name] = definition

    def get(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def list_tools(self) -> list[ToolDefinition]:
        return list(self._tools.values())

    def to_json_schemas(self) -> list[dict[str, Any]]:
        """Export all tools as JSON Schema for LLM function calling."""
        return [
            {
                "name": d.name,
                "description": d.description,
                "parameters": d.input_schema,
                "requires_human_approval": d.requires_human_approval,
                "approval_threshold": d.approval_threshold,
            }
            for d in self._tools.values()
        ]

    def execute(
        self, name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        """Execute a tool by name with validated arguments."""
        tool = self.get(name)
        if tool is None:
            return ToolResult(
                success=False,
                error=f"Unknown tool: {name}",
            )
        try:
            result = tool.func(**arguments)
            if isinstance(result, ToolResult):
                return result
            return ToolResult(success=True, output=result)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(success=False, error=str(exc))


# Global registry instance
registry = ToolRegistry()


def register_tool(
    name: str,
    description: str,
    input_schema: dict[str, Any],
    requires_human_approval: bool = False,
    approval_threshold: float | None = None,
):
    """Decorator to register a tool in the global registry."""

    def decorator(func: Callable) -> Callable:
        registry.register(
            ToolDefinition(
                name=name,
                description=description,
                input_schema=input_schema,
                func=func,
                requires_human_approval=requires_human_approval,
                approval_threshold=approval_threshold,
            )
        )
        return func

    return decorator