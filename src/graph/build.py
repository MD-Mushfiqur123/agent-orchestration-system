"""Build and compile the LangGraph orchestration graph."""

from __future__ import annotations

from typing import Any

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from src.graph.nodes import (
    supervisor_node,
    researcher_node,
    analyst_node,
    ops_node,
    writer_node,
    reviewer_node,
    memory_extraction_node,
    human_approval_node,
    final_synthesis_node,
    route_after_supervisor,
    route_after_worker,
    route_after_reviewer,
    route_after_human_approval,
)
from src.graph.state import AgentState
from src.config import settings


def build_graph() -> Any:
    """Build and compile the multi-agent orchestration graph.

    Returns:
        A compiled LangGraph StateGraph ready for invocation.
    """
    builder = StateGraph(AgentState)

    # Add nodes
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("researcher", researcher_node)
    builder.add_node("analyst", analyst_node)
    builder.add_node("ops", ops_node)
    builder.add_node("writer", writer_node)
    builder.add_node("reviewer", reviewer_node)
    builder.add_node("human_approval", human_approval_node)
    builder.add_node("memory_extraction", memory_extraction_node)
    builder.add_node("final_synthesis", final_synthesis_node)

    # Entry point
    builder.set_entry_point("supervisor")

    # Supervisor routes to workers or finish
    builder.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "researcher": "researcher",
            "analyst": "analyst",
            "ops": "ops",
            "writer": "writer",
            "final_synthesis": "final_synthesis",
            "human_approval": "human_approval",
        },
    )

    # Workers route back to supervisor, to human_approval, or to reviewer
    for worker in ["researcher", "analyst", "ops", "writer"]:
        builder.add_conditional_edges(
            worker,
            route_after_worker,
            {
                "supervisor": "supervisor",
                "human_approval": "human_approval",
                "reviewer": "reviewer",
            },
        )

    # Reviewer routes to memory_extraction or back to writer
    builder.add_conditional_edges(
        "reviewer",
        route_after_reviewer,
        {
            "writer": "writer",
            "memory_extraction": "memory_extraction",
        },
    )

    # Human approval routes back to supervisor
    builder.add_conditional_edges(
        "human_approval",
        route_after_human_approval,
        {
            "supervisor": "supervisor",
        },
    )

    # Memory extraction ends the flow
    builder.add_edge("memory_extraction", END)
    builder.add_edge("final_synthesis", END)

    # Checkpointer (in-memory for LangGraph state; PostgresMemory handles
    # structured persistence, audit trail, and task state separately)
    checkpointer = MemorySaver()

    graph = builder.compile(checkpointer=checkpointer)
    return graph