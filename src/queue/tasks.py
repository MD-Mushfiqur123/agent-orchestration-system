"""Celery tasks for running agent orchestration asynchronously."""

from __future__ import annotations

import time
from typing import Any

from src.queue.celery_app import celery_app
from src.graph.build import build_graph
from src.graph.state import AgentState
from src.memory import PostgresMemory


@celery_app.task(bind=True, name="run_agent_orchestration")
def run_agent_orchestration(
    self,
    thread_id: str,
    user_id: str,
    current_input: str,
    max_delegations: int = 10,
) -> dict[str, Any]:
    """Run the multi-agent orchestration graph asynchronously.

    This task runs the full LangGraph execution in a Celery worker,
    allowing the web/API frontend to remain responsive.
    """
    start_time = time.time()

    try:
        graph = build_graph()

        initial_state = AgentState(
            thread_id=thread_id,
            user_id=user_id,
            current_input=current_input,
            max_delegations=max_delegations,
            messages=[
                {"role": "human", "content": current_input},
            ],
        )

        config = {
            "configurable": {
                "thread_id": thread_id,
            },
            "recursion_limit": 50,
        }

        result = graph.invoke(initial_state.model_dump(), config=config)

        pg = PostgresMemory()
        pg.save_task_state(
            thread_id=thread_id,
            user_id=user_id,
            state_json=result,
            status=result.get("status", "completed"),
        )

        latency_ms = int((time.time() - start_time) * 1000)

        return {
            "status": "success",
            "thread_id": thread_id,
            "user_id": user_id,
            "final_answer": result.get("final_answer"),
            "confidence_score": result.get("confidence_score"),
            "tool_call_history": result.get("tool_call_history", []),
            "latency_ms": latency_ms,
        }

    except Exception as exc:
        return {
            "status": "error",
            "thread_id": thread_id,
            "error": str(exc),
            "latency_ms": int((time.time() - start_time) * 1000),
        }


@celery_app.task(name="memory_maintenance")
def memory_maintenance() -> dict[str, Any]:
    """Periodic task: consolidate duplicates and expire stale memories."""
    pg = PostgresMemory()
    consolidated = pg.consolidate_duplicates(threshold=0.85)
    expired = pg.expire_stale_memories(decay_days=30, importance_floor=0.5)

    return {
        "status": "success",
        "consolidated": consolidated,
        "expired": expired,
    }