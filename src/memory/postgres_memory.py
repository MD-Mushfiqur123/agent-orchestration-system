"""PostgreSQL-backed structured memory and LangGraph checkpointer store."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

import psycopg
from psycopg.rows import dict_row

from src.config import settings
from src.graph.state import AgentMemory, ToolCallRecord


class PostgresMemory:
    """Structured memory layer backed by PostgreSQL.

    Stores:
    - Long-term user memories (facts, preferences, episodes)
    - Tool call audit trail
    - Task state snapshots for recovery
    """

    def __init__(self, connection_string: str | None = None):
        self.conn_string = connection_string or settings.database_url_for_psycopg
        self._pool: psycopg_pool.ConnectionPool | None = None

    @property
    def pool(self) -> psycopg_pool.ConnectionPool:
        if self._pool is None:
            from psycopg_pool import ConnectionPool

            self._pool = ConnectionPool(
                conninfo=self.conn_string,
                kwargs={"autocommit": True, "row_factory": dict_row},
                min_size=1,
                max_size=10,
            )
            self._setup_schema()
        return self._pool

    def _setup_schema(self) -> None:
        """Create tables if they don't exist."""
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS agent_memories (
                        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                        user_id TEXT NOT NULL,
                        content TEXT NOT NULL,
                        memory_type TEXT NOT NULL DEFAULT 'fact',
                        importance_score REAL NOT NULL DEFAULT 1.0,
                        access_count INTEGER NOT NULL DEFAULT 0,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        last_accessed_at TIMESTAMPTZ,
                        embedding_id TEXT,
                        content_hash TEXT NOT NULL,
                        UNIQUE(user_id, content_hash)
                    );
                    CREATE INDEX IF NOT EXISTS idx_memories_user_id
                        ON agent_memories(user_id);
                    CREATE INDEX IF NOT EXISTS idx_memories_type
                        ON agent_memories(memory_type);
                    CREATE INDEX IF NOT EXISTS idx_memories_importance
                        ON agent_memories(importance_score DESC);

                    CREATE TABLE IF NOT EXISTS tool_audit_trail (
                        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                        thread_id TEXT NOT NULL,
                        tool_name TEXT NOT NULL,
                        arguments JSONB NOT NULL,
                        result TEXT,
                        error TEXT,
                        timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        approved_by_human BOOLEAN NOT NULL DEFAULT FALSE,
                        human_feedback TEXT
                    );
                    CREATE INDEX IF NOT EXISTS idx_audit_thread
                        ON tool_audit_trail(thread_id);
                    CREATE INDEX IF NOT EXISTS idx_audit_tool
                        ON tool_audit_trail(tool_name);

                    CREATE TABLE IF NOT EXISTS task_states (
                        thread_id TEXT PRIMARY KEY,
                        user_id TEXT NOT NULL,
                        state_json JSONB NOT NULL,
                        status TEXT NOT NULL DEFAULT 'running',
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    CREATE INDEX IF NOT EXISTS idx_task_states_user
                        ON task_states(user_id);
                """
                )

    # ------------------------------------------------------------------
    # Long-term memory
    # ------------------------------------------------------------------

    def save_memory(self, memory: AgentMemory) -> str:
        """Save a long-term memory, deduplicating by content hash per user."""
        import hashlib

        content_hash = hashlib.sha256(memory.content.encode()).hexdigest()

        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                # Check for existing duplicate
                cur.execute(
                    """
                    SELECT id, access_count, importance_score
                    FROM agent_memories
                    WHERE user_id = %s AND content_hash = %s
                    """,
                    (memory.user_id, content_hash),
                )
                existing = cur.fetchone()
                if existing:
                    # Bump access count and refresh
                    new_access = (existing["access_count"] or 0) + 1
                    cur.execute(
                        """
                        UPDATE agent_memories
                        SET access_count = %s,
                            last_accessed_at = NOW(),
                            importance_score = LEAST(importance_score + 0.1, 5.0)
                        WHERE id = %s
                        RETURNING id
                        """,
                        (new_access, existing["id"]),
                    )
                    return str(existing["id"])

                # Insert new
                memory_id = str(uuid.uuid4())
                cur.execute(
                    """
                    INSERT INTO agent_memories
                        (id, user_id, content, memory_type, importance_score,
                         access_count, created_at, embedding_id, content_hash)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (
                        memory_id,
                        memory.user_id,
                        memory.content,
                        memory.memory_type,
                        memory.importance_score,
                        memory.access_count,
                        datetime.now(timezone.utc),
                        memory.embedding_id,
                        content_hash,
                    ),
                )
                return memory_id

    def recall_memories(
        self, user_id: str, query: str | None = None, limit: int = 10
    ) -> list[AgentMemory]:
        """Recall relevant memories for a user.

        Always includes profile/preference facts; semantic query filters
        other facts by similarity if a query is provided.
        """
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                # Always include profile & preference facts (high importance)
                cur.execute(
                    """
                    SELECT id, user_id, content, memory_type, importance_score,
                           access_count, created_at, last_accessed_at, embedding_id
                    FROM agent_memories
                    WHERE user_id = %s
                      AND memory_type IN ('fact', 'preference')
                    ORDER BY importance_score DESC, access_count DESC
                    LIMIT %s
                    """,
                    (user_id, limit),
                )
                rows = cur.fetchall()
                memories = [self._row_to_memory(r) for r in rows]

                # If we have a semantic query, also fetch episodic facts
                if query:
                    cur.execute(
                        """
                        SELECT id, user_id, content, memory_type, importance_score,
                               access_count, created_at, last_accessed_at, embedding_id
                        FROM agent_memories
                        WHERE user_id = %s
                          AND memory_type = 'episode'
                          AND importance_score > 0.5
                        ORDER BY importance_score DESC, access_count DESC
                        LIMIT %s
                        """,
                        (user_id, limit // 2),
                    )
                    for r in cur.fetchall():
                        memories.append(self._row_to_memory(r))

                return memories

    def delete_memory(self, memory_id: str) -> bool:
        """Delete a memory by ID."""
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM agent_memories WHERE id = %s", (memory_id,))
                return cur.rowcount > 0

    def get_user_memories(self, user_id: str) -> list[AgentMemory]:
        """Get all memories for a user (for the dashboard)."""
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, user_id, content, memory_type, importance_score,
                           access_count, created_at, last_accessed_at, embedding_id
                    FROM agent_memories
                    WHERE user_id = %s
                    ORDER BY created_at DESC
                    """,
                    (user_id,),
                )
                return [self._row_to_memory(r) for r in cur.fetchall()]

    def consolidate_duplicates(
        self, threshold: float = 0.85
    ) -> int:
        """Cluster near-duplicate memories and merge them.

        This is a placeholder that would use ChromaDB embeddings for
        similarity clustering. Returns number of merges performed.
        """
        # In production, this would query ChromaDB for near-duplicates
        # and merge clusters into a single LLM-written summary.
        return 0

    def expire_stale_memories(
        self, decay_days: int = 30, importance_floor: float = 0.5
    ) -> int:
        """Delete memories that are stale and below importance floor."""
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    DELETE FROM agent_memories
                    WHERE created_at < NOW() - INTERVAL '%s days'
                      AND importance_score < %s
                      AND memory_type = 'episode'
                    """,
                    (decay_days, importance_floor),
                )
                return cur.rowcount or 0

    # ------------------------------------------------------------------
    # Tool audit trail
    # ------------------------------------------------------------------

    def log_tool_call(self, record: ToolCallRecord, thread_id: str) -> str:
        """Log a tool call to the audit trail."""
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                record_id = str(uuid.uuid4())
                cur.execute(
                    """
                    INSERT INTO tool_audit_trail
                        (id, thread_id, tool_name, arguments, result, error,
                         timestamp, approved_by_human, human_feedback)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (
                        record_id,
                        thread_id,
                        record.tool_name,
                        json.dumps(record.arguments),
                        record.result,
                        record.error,
                        record.timestamp,
                        record.approved_by_human,
                        record.human_feedback,
                    ),
                )
                return record_id

    def get_audit_trail(self, thread_id: str) -> list[dict[str, Any]]:
        """Get all tool calls for a thread."""
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, tool_name, arguments, result, error, timestamp,
                           approved_by_human, human_feedback
                    FROM tool_audit_trail
                    WHERE thread_id = %s
                    ORDER BY timestamp ASC
                    """,
                    (thread_id,),
                )
                return cur.fetchall()

    # ------------------------------------------------------------------
    # Task state persistence (for recovery across restarts)
    # ------------------------------------------------------------------

    def save_task_state(
        self, thread_id: str, user_id: str, state_json: dict[str, Any], status: str
    ) -> None:
        """Persist the full agent state for recovery."""
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO task_states (thread_id, user_id, state_json, status, updated_at)
                    VALUES (%s, %s, %s, %s, NOW())
                    ON CONFLICT (thread_id)
                    DO UPDATE SET state_json = EXCLUDED.state_json,
                                  status = EXCLUDED.status,
                                  updated_at = NOW()
                    """,
                    (thread_id, user_id, json.dumps(state_json), status),
                )

    def load_task_state(self, thread_id: str) -> dict[str, Any] | None:
        """Load a persisted task state."""
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT state_json, status FROM task_states WHERE thread_id = %s
                    """,
                    (thread_id,),
                )
                row = cur.fetchone()
                if row:
                    return {"state": row["state_json"], "status": row["status"]}
                return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_memory(row: dict[str, Any]) -> AgentMemory:
        return AgentMemory(
            id=str(row["id"]) if row.get("id") else None,
            user_id=row["user_id"],
            content=row["content"],
            memory_type=row["memory_type"],
            importance_score=float(row["importance_score"] or 1.0),
            access_count=int(row["access_count"] or 0),
            created_at=row["created_at"],
            last_accessed_at=row.get("last_accessed_at"),
            embedding_id=row.get("embedding_id"),
        )

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None