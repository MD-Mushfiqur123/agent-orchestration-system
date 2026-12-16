"""Tests for the LangGraph orchestration (mock LLM, no API keys needed)."""

from unittest.mock import MagicMock, patch

from src.graph.build import build_graph
from src.graph.state import AgentState


@patch("src.agents.base.ChatOpenAI")
@patch("src.agents.base.ChatAnthropic")
def test_graph_compiles(mock_anthropic, mock_openai):
    """Test that the graph compiles without errors."""
    mock_llm = MagicMock()
    mock_llm.bind_tools.return_value = mock_llm
    mock_llm.with_structured_output.return_value = mock_llm
    mock_llm.invoke.return_value = MagicMock(content="FINISH", tool_calls=[])
    mock_openai.return_value = mock_llm
    mock_anthropic.return_value = mock_llm

    graph = build_graph()
    assert graph is not None


def test_state_schema():
    """Test that AgentState can be instantiated."""
    state = AgentState(
        thread_id="test-1",
        user_id="user-1",
        current_input="Hello",
    )
    assert state.thread_id == "test-1"
    assert state.status == "running"