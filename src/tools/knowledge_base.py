"""Knowledge base search tool (BM25-style keyword search over JSON docs)."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from src.tools.registry import ToolResult, register_tool

KB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "knowledge_base.json")


def _load_kb() -> list[dict[str, Any]]:
    try:
        with open(KB_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def _search_kb(query: str, kb: list[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
    """Simple keyword-based relevance search."""
    query_terms = set(re.findall(r"\w+", query.lower()))
    scored = []
    for doc in kb:
        text = f"{doc.get('title','')} {doc.get('content','')}".lower()
        doc_terms = set(re.findall(r"\w+", text))
        overlap = len(query_terms & doc_terms)
        if overlap > 0:
            scored.append((overlap, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored[:limit]]


@register_tool(
    name="search_knowledge_base",
    description="Search the internal knowledge base for policies, FAQs, and procedures.",
    input_schema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query for knowledge base articles",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of results to return",
                "default": 5,
            },
        },
        "required": ["query"],
    },
)
def knowledge_base_tool(query: str, limit: int = 5) -> ToolResult:
    kb = _load_kb()
    results = _search_kb(query, kb, limit)
    if not results:
        return ToolResult(success=True, output="No relevant knowledge base articles found.")
    output = "\n\n".join(
        f"### {r.get('title','Untitled')}\n{r.get('content','')}"
        for r in results
    )
    return ToolResult(success=True, output=output)