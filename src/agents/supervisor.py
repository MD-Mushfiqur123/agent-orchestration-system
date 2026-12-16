"""Supervisor agent — routes tasks to specialist agents."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from src.agents.base import BaseAgent
from src.config import settings


class RouteDecision(BaseModel):
    """Supervisor routing decision."""

    next_agent: Literal["researcher", "analyst", "ops", "writer", "FINISH"] = Field(
        description="The next specialist agent to invoke, or FINISH if complete"
    )
    reasoning: str = Field(description="Brief reasoning for the routing decision")
    confidence: float = Field(
        default=0.8, description="Confidence in the routing decision (0-1)"
    )


class SupervisorAgent(BaseAgent):
    """Central supervisor that delegates work to specialist agents."""

    def __init__(self, provider: str | None = None, model: str | None = None):
        super().__init__(
            name="supervisor",
            provider=provider,
            model=model or settings.supervisor_model,
            temperature=0.2,
        )

    def get_system_prompt(self) -> str:
        return """You are the Supervisor of a multi-agent orchestration system.

Your job is to analyze the user's request and delegate work to the right specialist agent.

Available specialists:
- researcher: Web research, knowledge base lookup, fact-finding
- analyst: Calculations, data analysis, numerical reasoning
- ops: Order lookup, ticket creation, refunds, customer support actions
- writer: Drafting responses, synthesizing findings, writing final answers

Rules:
1. Delegate to ONE specialist at a time. Do not route to multiple agents simultaneously.
2. Each specialist returns results to you; you then decide the next step.
3. If the request is fully answered, route to FINISH.
4. If a tool call requires human approval (refunds > $100, sending emails), the system will pause for human review.
5. Track your delegation count — do not exceed 10 delegations per task.
6. Be concise in your reasoning.

Always respond with a valid RouteDecision: next_agent and reasoning."""

    def route(self, state: dict[str, Any]) -> RouteDecision:
        """Analyze state and return a routing decision."""
        messages = state.get("messages", [])
        delegation_count = state.get("delegation_count", 0)

        # Add context about delegation count
        context_messages = list(messages)
        context_messages.append({
            "role": "human",
            "content": f"Delegation count so far: {delegation_count}. Max allowed: 10. Decide the next agent or FINISH.",
        })

        return self.structured_invoke(context_messages, RouteDecision)


class ReviewerAgent(BaseAgent):
    """Reviewer agent — validates output from specialists using a different LLM provider."""

    def __init__(self, provider: str | None = None, model: str | None = None):
        super().__init__(
            name="reviewer",
            provider=provider or settings.reviewer_llm_provider,
            model=model or settings.reviewer_model,
            temperature=0.2,
        )

    def get_system_prompt(self) -> str:
        return """You are a Reviewer agent in a multi-agent orchestration system.

Your job is to critically evaluate the output produced by a specialist agent.

Review criteria:
1. Accuracy: Is the information correct and well-supported?
2. Completeness: Does it fully address the user's request?
3. Tool usage: Were tools used correctly and with proper arguments?
4. Safety: Were risky actions (refunds, emails) properly flagged for human approval?
5. Tone: Is the response appropriate and helpful?

Verdict options:
- accept: The output is good quality, deliver it to the user.
- revise: The output needs improvements. Provide specific feedback.
- reject: The output is fundamentally flawed. Do not deliver.

Always respond with a structured ReviewVerdict: verdict, feedback, confidence."""

    def review(self, state: dict[str, Any], agent_output: str) -> dict[str, Any]:
        """Review agent output and return a verdict."""
        messages = [
            {
                "role": "human",
                "content": f"""Original request: {state.get('current_input', '')}

Specialist output to review:
{agent_output}

Review this output and provide your verdict (accept/revise/reject) with feedback and confidence.""",
            }
        ]

        from pydantic import BaseModel

        class ReviewVerdict(BaseModel):
            verdict: str = Field(description="accept, revise, or reject")
            feedback: str = Field(description="Detailed feedback for the specialist")
            confidence: float = Field(default=0.8, description="Confidence in the verdict (0-1)")

        result = self.structured_invoke(messages, ReviewVerdict)
        return {
            "verdict": result.verdict,
            "feedback": result.feedback,
            "confidence": result.confidence,
        }