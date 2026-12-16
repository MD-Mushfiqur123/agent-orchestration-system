"""Tests for the memory layer (PostgreSQL + ChromaDB)."""

from src.graph.state import AgentMemory


def test_memory_creation():
    """Test that AgentMemory can be created."""
    memory = AgentMemory(
        user_id="user-1",
        content="Test memory content",
        memory_type="fact",
        importance_score=2.0,
    )
    assert memory.user_id == "user-1"
    assert memory.content == "Test memory content"
    assert memory.importance_score == 2.0