"""Graph nodes for the multi-agent orchestration system.

Each node is a function that takes the AgentState and returns a partial update.
Nodes interact with agents, tools, memory, and human-in-the-loop approvals.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.types import Command, interrupt

from src.agents import (
    AnalystAgent,
    OpsAgent,
    ResearcherAgent,
    ReviewerAgent,
    SupervisorAgent,
    WriterAgent,
)
from src.config import settings
from src.memory import ChromaMemory, PostgresMemory
from src.tools import registry as tool_registry
from src.graph.state import AgentState, AgentMemory, Subtask, ToolCallRecord

# ---------------------------------------------------------------------------
# Shared instances
# ---------------------------------------------------------------------------

_postgres: PostgresMemory | None = None
_chroma: ChromaMemory | None = None

_supervisor = SupervisorAgent()
_reviewer = ReviewerAgent()
_researcher = ResearcherAgent()
_analyst = AnalystAgent()
_ops = OpsAgent()
_writer = WriterAgent()


def _get_postgres() -> PostgresMemory:
    global _postgres
    if _postgres is None:
        _postgres = PostgresMemory()
    return _postgres


def _get_chroma() -> ChromaMemory:
    global _chroma
    if _chroma is None:
        _chroma = ChromaMemory()
    return _chroma


# ---------------------------------------------------------------------------
# Node: Supervisor — decides which agent to route to next
# ---------------------------------------------------------------------------

def supervisor_node(state: AgentState) -> dict[str, Any]:
    """Supervisor routes to the next specialist agent."""
    start = time.time()

    # If we've hit max delegations, force finish
    if state.delegation_count >= state.max_delegations:
        return {
            "next_agent": "FINISH",
            "status": "completed",
            "error": "Max delegations reached",
        }

    # Build conversation context for the supervisor
    messages = state.messages[-10:] if state.messages else []

    decision = _supervisor.route({
        "messages": messages,
        "current_input": state.current_input,
        "delegation_count": state.delegation_count,
        "recalled_memories": [m.content for m in state.recalled_memories],
    })

    return {
        "next_agent": decision.next_agent,
        "delegation_count": state.delegation_count + 1,
        "updated_at": time.time(),
    }


# ---------------------------------------------------------------------------
# Node: Human Approval Gate — HITL for risky tool calls
# ---------------------------------------------------------------------------

def human_approval_node(state: AgentState) -> dict[str, Any]:
    """Pause for human approval of a risky tool call.

    This node uses LangGraph's interrupt() to pause execution.
    The human can approve, edit, or reject the tool call.

    Flow:
    1. First call: interrupt() suspends the graph. graph.invoke() returns
       with interrupt info; caller inspects via graph.get_state(config).
    2. Resume: caller calls graph.invoke(Command(resume=decision), config).
       The node re-executes; interrupt() now returns the resume decision.
    """
    tool_call = state.hitl_tool_call
    if not tool_call:
        return {"status": "failed", "error": "No tool call pending for approval"}

    # Build the interrupt payload
    interrupt_payload = {
        "tool_name": tool_call.tool_name,
        "arguments": tool_call.arguments,
        "requires_approval": True,
        "thread_id": state.thread_id,
        "message": f"Human approval required for {tool_call.tool_name}",
        "context": tool_call.arguments.get("approval_context", {}),
    }

    # Suspend the graph. On first call this never returns — LangGraph pauses.
    # On resume (Command(resume=...)), interrupt() returns the resume value.
    resume_data = interrupt(interrupt_payload)

    # Only reached after a resume. resume_data is the dict passed to Command(resume=...)
    if not isinstance(resume_data, dict):
        # No valid resume data — treat as rejected
        return {
            "hitl_approved": False,
            "hitl_required": False,
            "hitl_tool_call": None,
            "status": "failed",
            "error": "No resume data provided",
        }

    approved = resume_data.get("approved", False)
    feedback = resume_data.get("feedback", "")
    edited_args = resume_data.get("edited_arguments")

    tool_call.approved_by_human = approved
    tool_call.human_feedback = feedback

    pg = _get_postgres()

    if approved:
        # Update arguments if edited
        if edited_args:
            tool_call.arguments = edited_args

        # Log to audit trail
        pg.log_tool_call(tool_call, state.thread_id)

        return {
            "hitl_approved": True,
            "hitl_feedback": feedback,
            "hitl_required": False,
            "hitl_tool_call": None,
            "tool_call_history": state.tool_call_history + [tool_call],
            "status": "running",
        }
    else:
        # Rejected
        tool_call.error = f"Rejected by human: {feedback}"
        pg.log_tool_call(tool_call, state.thread_id)

        return {
            "hitl_approved": False,
            "hitl_feedback": feedback,
            "hitl_required": False,
            "hitl_tool_call": None,
            "tool_call_history": state.tool_call_history + [tool_call],
            "status": "running",
            "error": f"Tool call rejected: {feedback}",
        }


# ---------------------------------------------------------------------------
# Node: Worker nodes (researcher, analyst, ops, writer)
# ---------------------------------------------------------------------------

def _execute_tool_calls(
    tool_calls: list[Any],
    state: AgentState,
) -> tuple[list[ToolMessage], list[ToolCallRecord], bool, str | None]:
    """Execute a list of tool calls from an LLM.

    Returns: (tool_messages, tool_call_records, hitl_required, hitl_reason)
    """
    tool_messages: list[ToolMessage] = []
    tool_call_records: list[ToolCallRecord] = []
    hitl_required = False
    hitl_tool_call: ToolCallRecord | None = None
    hitl_reason: str | None = None

    pg = _get_postgres()

    for tool_call in tool_calls:
        tool_name = tool_call.get("name") if isinstance(tool_call, dict) else getattr(tool_call, "name", None)
        raw_args = tool_call.get("arguments") if isinstance(tool_call, dict) else getattr(tool_call, "args", {})

        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {"query": raw_args}
        else:
            args = dict(raw_args)

        record = ToolCallRecord(
            tool_name=tool_name or "unknown",
            arguments=args,
        )

        # Check if tool requires human approval
        tool_def = tool_registry.get(tool_name or "")
        requires_approval = False
        approval_context = None
        if tool_def:
            requires_approval = tool_def.requires_human_approval
            if tool_def.approval_threshold:
                threshold = (
                    tool_def.approval_threshold()
                    if callable(tool_def.approval_threshold)
                    else tool_def.approval_threshold
                )
                amount = args.get("amount", 0)
                if isinstance(amount, (int, float)) and amount > threshold:
                    requires_approval = True
                    approval_context = {
                        "tool": tool_name,
                        "amount": amount,
                        "threshold": threshold,
                    }

        if requires_approval and settings.enable_hitl:
            # Pause for human approval
            record.arguments = args
            record.approved_by_human = False
            hitl_required = True
            hitl_tool_call = record
            hitl_reason = f"Tool {tool_name} requires human approval"

            # Create a tool message indicating pending approval
            tool_messages.append(ToolMessage(
                content=f"⏸️ {tool_name} paused for human approval. Amount/args require review.",
                tool_call_id=tool_call.get("id", str(uuid.uuid4())) if isinstance(tool_call, dict) else str(uuid.uuid4()),
            ))
            break  # Stop executing further tools on this turn
        else:
            # Execute the tool
            result = tool_registry.execute(tool_name or "", args)
            record.result = str(result.output) if result.success else None
            record.error = result.error

            # Log to audit trail
            pg.log_tool_call(record, state.thread_id)

            tool_call_records.append(record)

            tool_messages.append(ToolMessage(
                content=json.dumps(result.output) if result.success else f"Error: {result.error}",
                tool_call_id=tool_call.get("id", str(uuid.uuid4())) if isinstance(tool_call, dict) else str(uuid.uuid4()),
            ))

    return tool_messages, tool_call_records, hitl_required, hitl_reason


def researcher_node(state: AgentState) -> dict[str, Any]:
    """Researcher node: knowledge base search and memory recall."""
    start = time.time()

    # First, recall memories
    pg = _get_postgres()
    memories = pg.recall_memories(state.user_id, query=state.current_input, limit=5)

    # Build messages for the researcher
    messages = list(state.messages)
    messages.append({
        "role": "human",
        "content": f"Task: {state.current_input}\n\nRelevant user memories: {[m.content for m in memories]}",
    })

    # Get tool schemas for the researcher
    researcher_tools = [
        tool_registry.get("search_knowledge_base"),
        tool_registry.get("recall_memory"),
    ]
    tool_schemas = [
        {
            "name": t.name,
            "description": t.description,
            "parameters": t.input_schema,
        }
        for t in researcher_tools if t
    ]

    # Invoke researcher
    response = _researcher.invoke(messages, tool_schemas)

    # Extract tool calls
    tool_calls = []
    if hasattr(response, "tool_calls") and response.tool_calls:
        tool_calls = response.tool_calls

    # Execute tools
    tool_messages, tool_call_records, hitl_required, hitl_reason = _execute_tool_calls(
        tool_calls, state
    )

    # Build response content
    content = response.content if hasattr(response, "content") else str(response)
    if tool_messages:
        content += "\n\nTool results:\n" + "\n".join(m.content for m in tool_messages)

    latency = int((time.time() - start) * 1000)

    return {
        "messages": state.messages + [{"role": "assistant", "content": content}] + [
            {"role": "tool", "content": m.content} for m in tool_messages
        ],
        "tool_call_history": state.tool_call_history + tool_call_records,
        "recalled_memories": memories,
        "hitl_required": hitl_required,
        "hitl_tool_call": hitl_tool_call,
        "latency_ms": state.latency_ms + latency,
    }


def analyst_node(state: AgentState) -> dict[str, Any]:
    """Analyst node: calculations and data analysis."""
    start = time.time()

    messages = list(state.messages)
    messages.append({
        "role": "human",
        "content": f"Task: {state.current_input}",
    })

    analyst_tools = [tool_registry.get("calculate")]
    tool_schemas = [
        {
            "name": t.name,
            "description": t.description,
            "parameters": t.input_schema,
        }
        for t in analyst_tools if t
    ]

    response = _analyst.invoke(messages, tool_schemas)

    tool_calls = []
    if hasattr(response, "tool_calls") and response.tool_calls:
        tool_calls = response.tool_calls

    tool_messages, tool_call_records, hitl_required, hitl_reason = _execute_tool_calls(
        tool_calls, state
    )

    content = response.content if hasattr(response, "content") else str(response)
    if tool_messages:
        content += "\n\nCalculation results:\n" + "\n".join(m.content for m in tool_messages)

    latency = int((time.time() - start) * 1000)

    return {
        "messages": state.messages + [{"role": "assistant", "content": content}] + [
            {"role": "tool", "content": m.content} for m in tool_messages
        ],
        "tool_call_history": state.tool_call_history + tool_call_records,
        "hitl_required": hitl_required,
        "hitl_tool_call": hitl_tool_call,
        "latency_ms": state.latency_ms + latency,
    }


def ops_node(state: AgentState) -> dict[str, Any]:
    """Ops node: order lookup, tickets, refunds, emails."""
    start = time.time()

    messages = list(state.messages)
    messages.append({
        "role": "human",
        "content": f"Task: {state.current_input}",
    })

    ops_tools = [
        tool_registry.get("lookup_order"),
        tool_registry.get("create_ticket"),
        tool_registry.get("lookup_ticket"),
        tool_registry.get("issue_refund"),
        tool_registry.get("send_email"),
    ]
    tool_schemas = [
        {
            "name": t.name,
            "description": t.description,
            "parameters": t.input_schema,
            "requires_human_approval": t.requires_human_approval,
        }
        for t in ops_tools if t
    ]

    response = _ops.invoke(messages, tool_schemas)

    tool_calls = []
    if hasattr(response, "tool_calls") and response.tool_calls:
        tool_calls = response.tool_calls

    tool_messages, tool_call_records, hitl_required, hitl_reason = _execute_tool_calls(
        tool_calls, state
    )

    content = response.content if hasattr(response, "content") else str(response)
    if tool_messages:
        content += "\n\nAction results:\n" + "\n".join(m.content for m in tool_messages)

    latency = int((time.time() - start) * 1000)

    return {
        "messages": state.messages + [{"role": "assistant", "content": content}] + [
            {"role": "tool", "content": m.content} for m in tool_messages
        ],
        "tool_call_history": state.tool_call_history + tool_call_records,
        "hitl_required": hitl_required,
        "hitl_tool_call": hitl_tool_call,
        "latency_ms": state.latency_ms + latency,
    }


def writer_node(state: AgentState) -> dict[str, Any]:
    """Writer node: draft the final response."""
    start = time.time()

    # Build context from all previous messages
    context = "\n".join(
        f"{m['role']}: {m['content']}" for m in state.messages[-5:]
    )

    memories_text = "\n".join(
        f"- {m.content}" for m in state.recalled_memories
    ) if state.recalled_memories else "No relevant memories."

    messages = [
        {
            "role": "human",
            "content": f"""Original request: {state.current_input}

Conversation context:
{context}

User memories:
{memories_text}

Draft the final response to the user. Be concise, personal, and address all parts of their request.""",
        }
    ]

    response = _writer.invoke(messages)

    content = response.content if hasattr(response, "content") else str(response)

    latency = int((time.time() - start) * 1000)

    return {
        "messages": state.messages + [{"role": "assistant", "content": content}],
        "final_answer": content,
        "review_required": True,
        "latency_ms": state.latency_ms + latency,
    }


# ---------------------------------------------------------------------------
# Node: Reviewer — cross-provider validation
# ---------------------------------------------------------------------------

def reviewer_node(state: AgentState) -> dict[str, Any]:
    """Reviewer node: validates output using a different LLM provider."""
    start = time.time()

    agent_output = state.final_answer or ""
    if not agent_output:
        return {
            "review_verdict": "reject",
            "review_feedback": "No output to review",
            "review_required": False,
        }

    review_result = _reviewer.review(state.model_dump(), agent_output)

    return {
        "review_verdict": review_result["verdict"],
        "review_feedback": review_result["feedback"],
        "review_required": False,
        "revision_cycle": state.revision_cycle + 1,
        "latency_ms": state.latency_ms + int((time.time() - start) * 1000),
    }


# ---------------------------------------------------------------------------
# Node: Memory Extraction — save new facts/preferences to long-term memory
# ---------------------------------------------------------------------------

def memory_extraction_node(state: AgentState) -> dict[str, Any]:
    """Extract new facts/preferences from the conversation and save to memory."""
    pg = _get_postgres()
    chroma = _get_chroma()

    new_memories = []

    # Extract user name if mentioned
    import re
    name_match = re.search(r"my name is (\w+)", state.current_input, re.IGNORECASE)
    if name_match:
        memory = AgentMemory(
            user_id=state.user_id,
            content=f"User's name is {name_match.group(1)}",
            memory_type="fact",
            importance_score=3.0,
        )
        mem_id = pg.save_memory(memory)
        new_memories.append(memory)

    # Extract preferences
    preference_match = re.search(
        r"i prefer (.+)", state.current_input, re.IGNORECASE
    )
    if preference_match:
        memory = AgentMemory(
            user_id=state.user_id,
            content=f"User preference: {preference_match.group(1)}",
            memory_type="preference",
            importance_score=2.5,
        )
        mem_id = pg.save_memory(memory)
        new_memories.append(memory)

    # Save task completion as an episode
    memory = AgentMemory(
        user_id=state.user_id,
        content=f"Task: {state.current_input[:100]}... Completed with status: {state.status}",
        memory_type="episode",
        importance_score=1.5,
    )
    mem_id = pg.save_memory(memory)
    new_memories.append(memory)

    return {
        "new_memories": new_memories,
        "status": "completed",
    }


# ---------------------------------------------------------------------------
# Node: Final Synthesis — combine everything into final answer
# ---------------------------------------------------------------------------

def final_synthesis_node(state: AgentState) -> dict[str, Any]:
    """Final synthesis: prepare the completed state."""
    return {
        "status": "completed",
        "updated_at": time.time(),
    }


# ---------------------------------------------------------------------------
# Routing functions (conditional edges)
# ---------------------------------------------------------------------------

def route_after_supervisor(state: AgentState) -> str:
    """Route from supervisor to the next agent."""
    next_agent = state.next_agent or "FINISH"

    if next_agent == "FINISH":
        return "final_synthesis"

    if state.hitl_required and state.hitl_tool_call:
        return "human_approval"

    return next_agent


def route_after_worker(state: AgentState) -> str:
    """Route after a worker agent completes."""
    if state.hitl_required and state.hitl_tool_call:
        return "human_approval"

    # If the worker produced output and review is needed, go to reviewer
    if state.review_required and state.revision_cycle < state.max_revision_cycles:
        return "reviewer"

    # Otherwise go back to supervisor for next step
    return "supervisor"


def route_after_reviewer(state: AgentState) -> str:
    """Route after reviewer verdict."""
    verdict = state.review_verdict

    if verdict == "accept":
        return "memory_extraction"
    elif verdict == "revise" and state.revision_cycle < state.max_revision_cycles:
        return "writer"  # Send back to writer with feedback
    else:
        # Reject or max revisions — go to memory extraction anyway
        return "memory_extraction"


def route_after_human_approval(state: AgentState) -> str:
    """Route after human approval decision."""
    if state.hitl_approved:
        return "supervisor"  # Continue with approved action
    else:
        return "supervisor"  # Rejected — supervisor decides what to do next