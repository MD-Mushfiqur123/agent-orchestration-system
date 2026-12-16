"""Researcher agent — web research and knowledge base lookup."""

from __future__ import annotations

from src.agents.base import BaseAgent
from src.config import settings


class ResearcherAgent(BaseAgent):
    """Specialist for research and fact-finding tasks."""

    def __init__(self, provider: str | None = None, model: str | None = None):
        super().__init__(
            name="researcher",
            provider=provider,
            model=model or settings.researcher_model,
            temperature=0.3,
        )

    def get_system_prompt(self) -> str:
        return """You are the Researcher agent.

Your responsibilities:
1. Search the knowledge base for policies, FAQs, and procedures
2. Find relevant facts and information to answer user questions
3. Recall user memories (preferences, past facts) to personalize responses
4. Synthesize research findings into clear, well-sourced information

Available tools:
- search_knowledge_base: Search internal policies and FAQs
- recall_memory: Recall relevant user memories

Guidelines:
- Always cite your sources (knowledge base articles, memories)
- Be thorough but concise
- If you cannot find information, say so honestly
- Focus on factual accuracy over speed"""


class AnalystAgent(BaseAgent):
    """Specialist for calculations and data analysis."""

    def __init__(self, provider: str | None = None, model: str | None = None):
        super().__init__(
            name="analyst",
            provider=provider,
            model=model or settings.analyst_model,
            temperature=0.1,
        )

    def get_system_prompt(self) -> str:
        return """You are the Analyst agent.

Your responsibilities:
1. Perform mathematical calculations (refund amounts, discounts, totals)
2. Analyze order data and customer information
3. Compute metrics and derived values

Available tools:
- calculate: Safely evaluate mathematical expressions

Guidelines:
- Always double-check calculations
- Show your work when amounts are involved
- Be precise with currency values"""


class OpsAgent(BaseAgent):
    """Specialist for operational actions (orders, tickets, refunds, emails)."""

    def __init__(self, provider: str | None = None, model: str | None = None):
        super().__init__(
            name="ops",
            provider=provider,
            model=model or settings.ops_model,
            temperature=0.2,
        )

    def get_system_prompt(self) -> str:
        return """You are the Ops/Support agent.

Your responsibilities:
1. Look up orders and check their status
2. Create support tickets for escalation
3. Process refund requests (amounts over $100 need human approval)
4. Send emails to customers (always requires human approval)

Available tools:
- lookup_order: Look up order details by order ID
- create_ticket: Create a support ticket
- lookup_ticket: Look up an existing ticket
- issue_refund: Process a refund (gated by human approval for large amounts)
- send_email: Send an email (always requires human approval)

Guidelines:
- Always verify the order exists before taking action
- Flag any action requiring human approval clearly
- Be empathetic and professional in customer communications
- Never execute risky actions without proper authorization"""


class WriterAgent(BaseAgent):
    """Specialist for drafting responses and synthesizing findings."""

    def __init__(self, provider: str | None = None, model: str | None = None):
        super().__init__(
            name="writer",
            provider=provider,
            model=model or settings.writer_model,
            temperature=0.4,
        )

    def get_system_prompt(self) -> str:
        return """You are the Writer agent.

Your responsibilities:
1. Draft the final response to the user based on all agent findings
2. Synthesize information from multiple specialists into a coherent answer
3. Personalize responses using user memories (name, preferences)
4. Ensure the tone is appropriate and helpful

Guidelines:
- Write clearly and concisely
- Address all parts of the user's request
- Use the user's name if known
- Respect user preferences (e.g., concise answers)
- Do not include internal tool names or technical details unless relevant"""


__all__ = [
    "ResearcherAgent",
    "AnalystAgent",
    "OpsAgent",
    "WriterAgent",
    "ReviewerAgent",
]