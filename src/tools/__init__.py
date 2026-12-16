"""Typed tool registry for the multi-agent system."""

from .registry import ToolRegistry, ToolResult, register_tool, registry

# Import all tool modules to trigger @register_tool decorators
from . import knowledge_base  # noqa: F401
from . import calculator     # noqa: F401
from . import order          # noqa: F401
from . import ticket         # noqa: F401
from . import refund         # noqa: F401
from . import email          # noqa: F401
from . import memory_tools   # noqa: F401

__all__ = [
    "ToolRegistry",
    "ToolResult",
    "register_tool",
    "registry",
    "knowledge_base",
    "calculator",
    "order",
    "ticket",
    "refund",
    "email",
    "memory_tools",
]