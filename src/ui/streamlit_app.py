"""Streamlit dashboard for the Agent Orchestration System.

Features:
- Chat with the multi-agent system
- Human-in-the-loop approval queue
- Memory browser and management
- Audit trail viewer
- System status
"""

from __future__ import annotations

import json
import uuid

import streamlit as st
from langgraph.types import Command

from src.graph.build import build_graph
from src.graph.state import AgentState
from src.memory import PostgresMemory, ChromaMemory

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Agent Orchestration System",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Agent Orchestration System")
st.caption("Multi-agent orchestration with LangGraph · HITL · Postgres + ChromaDB · Celery")

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"thread-{uuid.uuid4().hex[:8]}"
if "user_id" not in st.session_state:
    st.session_state.user_id = f"user-{uuid.uuid4().hex[:8]}"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_approval" not in st.session_state:
    st.session_state.pending_approval = None
if "graph" not in st.session_state:
    st.session_state.graph = build_graph()

pg = PostgresMemory()
chroma = ChromaMemory()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("👤 Session")
    st.text_input("Thread ID", value=st.session_state.thread_id, key="thread_id_input")
    st.text_input("User ID", value=st.session_state.user_id, key="user_id_input")
    st.divider()

    st.header("🧠 Memory")
    if st.button("View My Memories"):
        memories = pg.get_user_memories(st.session_state.user_id)
        st.session_state._viewing_memories = memories

    if st.button("🗑️ Clear My Memories (Right to Forget)"):
        chroma.reset_user(st.session_state.user_id)
        st.success("Memories cleared.")

    st.divider()

    st.header("⚙️ System")
    st.write(f"**Thread:** `{st.session_state.thread_id}`")
    st.write(f"**User:** `{st.session_state.user_id}`")
    st.write(f"**HITL:** Enabled")

    if st.button("🔄 New Conversation"):
        st.session_state.thread_id = f"thread-{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.session_state.pending_approval = None
        st.rerun()

# ---------------------------------------------------------------------------
# Pending Approval Section
# ---------------------------------------------------------------------------

if st.session_state.pending_approval:
    st.warning("⏸️ **Human Approval Required**")
    approval = st.session_state.pending_approval

    with st.container():
        st.subheader(f"Tool: {approval['tool_name']}")
        st.code(json.dumps(approval.get("arguments", {}), indent=2))
        st.caption(approval.get("message", ""))

        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("✅ Approve", type="primary"):
                graph = st.session_state.graph
                config = {"configurable": {"thread_id": st.session_state.thread_id}}
                try:
                    result = graph.invoke(
                        Command(resume={"approved": True, "feedback": ""}),
                        config=config,
                    )
                    st.session_state.pending_approval = None
                    st.success("Approved! Execution resumed.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Error resuming: {exc}")
        with col2:
            if st.button("❌ Reject"):
                graph = st.session_state.graph
                config = {"configurable": {"thread_id": st.session_state.thread_id}}
                try:
                    result = graph.invoke(
                        Command(resume={"approved": False, "feedback": "Rejected by user"}),
                        config=config,
                    )
                    st.session_state.pending_approval = None
                    st.info("Rejected. Execution continued with rejection.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Error: {exc}")
        with col3:
            if st.button("📝 Edit & Approve"):
                st.session_state._editing_approval = True

    if st.session_state.get("_editing_approval"):
        edited = st.text_area(
            "Edit arguments (JSON)",
            value=json.dumps(approval.get("arguments", {}), indent=2),
            height=200,
        )
        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ Approve Edited"):
                try:
                    edited_args = json.loads(edited)
                    graph = st.session_state.graph
                    config = {"configurable": {"thread_id": st.session_state.thread_id}}
                    result = graph.invoke(
                        Command(
                            resume={
                                "approved": True,
                                "feedback": "",
                                "edited_arguments": edited_args,
                            }
                        ),
                        config=config,
                    )
                    st.session_state.pending_approval = None
                    st.session_state._editing_approval = False
                    st.success("Approved with edits!")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Error: {exc}")
        with col2:
            if st.button("↩️ Cancel"):
                st.session_state._editing_approval = False
                st.rerun()

# ---------------------------------------------------------------------------
# Main Chat Interface
# ---------------------------------------------------------------------------

st.header("💬 Chat")

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Chat input
if prompt := st.chat_input("Ask the multi-agent system..."):
    st.session_state.messages.append({"role": "human", "content": prompt})

    with st.chat_message("human"):
        st.write(prompt)

    # Run the graph
    with st.chat_message("assistant"):
        with st.spinner("Agents working..."):
            try:
                graph = st.session_state.graph
                config = {"configurable": {"thread_id": st.session_state.thread_id}}

                initial_state = AgentState(
                    thread_id=st.session_state.thread_id,
                    user_id=st.session_state.user_id,
                    current_input=prompt,
                    messages=st.session_state.messages,
                )

                result = graph.invoke(initial_state.model_dump(), config=config)

                # Normalize result to dict
                if hasattr(result, "model_dump"):
                    result = result.model_dump()

                # Check for pending approval
                if result.get("hitl_required") and result.get("hitl_tool_call"):
                    tc = result["hitl_tool_call"]
                    tc_dict = tc.model_dump() if hasattr(tc, "model_dump") else dict(tc)
                    st.session_state.pending_approval = {
                        "tool_name": tc_dict.get("tool_name", "unknown"),
                        "arguments": tc_dict.get("arguments", {}),
                        "message": "Human approval required for this action",
                    }
                    st.warning("⏸️ Waiting for human approval...")
                else:
                    final_answer = result.get("final_answer", "Task completed.")
                    st.write(final_answer)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": final_answer}
                    )

                    # Show metadata
                    with st.expander("📊 Run Details"):
                        st.write(f"**Status:** {result.get('status')}")
                        st.write(f"**Latency:** {result.get('latency_ms', 0)}ms")
                        st.write(f"**Delegations:** {result.get('delegation_count', 0)}")
                        if result.get("tool_call_history"):
                            st.json(result["tool_call_history"])

            except Exception as exc:
                exc_str = str(exc)
                st.error(f"Error: {exc_str}")
                # Check if it's a LangGraph interrupt
                if "interrupt" in exc_str.lower() or "__interrupt__" in exc_str:
                    st.warning("⏸️ Graph paused for human approval")
                    st.session_state.pending_approval = {
                        "tool_name": "unknown",
                        "arguments": {},
                        "message": "Graph paused - please approve in the sidebar",
                    }

# ---------------------------------------------------------------------------
# Memory Viewer
# ---------------------------------------------------------------------------

if st.session_state.get("_viewing_memories"):
    st.divider()
    st.header("🧠 Your Memories")
    memories = st.session_state._viewing_memories
    if not memories:
        st.info("No memories yet. Chat with the system to create some.")
    else:
        for mem in memories:
            with st.expander(f"{mem.memory_type} · importance {mem.importance_score:.1f}"):
                st.write(mem.content)
                st.caption(f"Created: {mem.created_at} | Accesses: {mem.access_count}")
                if st.button("🗑️ Delete", key=f"del_{mem.id}"):
                    pg.delete_memory(str(mem.id))
                    st.rerun()

# ---------------------------------------------------------------------------
# Audit Trail
# ---------------------------------------------------------------------------

st.divider()
with st.expander("📋 Audit Trail (Recent Tool Calls)"):
    try:
        audit = pg.get_audit_trail(st.session_state.thread_id)
        if not audit:
            st.info("No tool calls yet.")
        else:
            for entry in audit[-10:]:
                status = "✅" if entry.get("approved_by_human") else "⏳"
                st.write(
                    f"{status} **{entry.get('tool_name')}** at {entry.get('timestamp')}"
                )
                if entry.get("error"):
                    st.error(entry["error"])
    except Exception:
        st.info("Audit trail not available.")