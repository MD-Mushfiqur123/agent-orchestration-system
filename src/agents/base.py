"""Base agent class with LLM provider abstraction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

from src.config import settings


class BaseAgent(ABC):
    """Base class for all specialist agents."""

    def __init__(
        self,
        name: str,
        provider: str | None = None,
        model: str | None = None,
        temperature: float = 0.3,
    ):
        self.name = name
        self.provider = provider or settings.default_llm_provider
        self.model = model or settings.supervisor_model
        self.temperature = temperature
        self.llm = self._create_llm()

    def _create_llm(self):
        if self.provider == "anthropic":
            return ChatAnthropic(
                model=self.model,
                anthropic_api_key=settings.anthropic_api_key,
                temperature=self.temperature,
            )
        return ChatOpenAI(
            model=self.model,
            openai_api_key=settings.openai_api_key,
            temperature=self.temperature,
        )

    @abstractmethod
    def get_system_prompt(self) -> str:
        """Return the system prompt for this agent."""

    def invoke(self, messages: list[dict[str, str]], tools: list[dict[str, Any]] | None = None) -> Any:
        """Invoke the LLM with optional tool binding."""
        lc_messages = [SystemMessage(content=self.get_system_prompt())]
        for m in messages:
            if m["role"] == "human":
                lc_messages.append(HumanMessage(content=m["content"]))
            elif m["role"] == "system":
                lc_messages.append(SystemMessage(content=m["content"]))
            else:
                lc_messages.append(HumanMessage(content=m["content"]))

        if tools:
            llm_with_tools = self.llm.bind_tools(tools)
            return llm_with_tools.invoke(lc_messages)
        return self.llm.invoke(lc_messages)

    def structured_invoke(
        self,
        messages: list[dict[str, str]],
        schema: type[Any],
    ) -> Any:
        """Invoke with structured output (Pydantic schema)."""
        from langchain_core.pydantic_v1 import BaseModel as LCBaseModel

        lc_messages = [SystemMessage(content=self.get_system_prompt())]
        for m in messages:
            if m["role"] == "human":
                lc_messages.append(HumanMessage(content=m["content"]))
            else:
                lc_messages.append(HumanMessage(content=m["content"]))

        structured_llm = self.llm.with_structured_output(schema)
        return structured_llm.invoke(lc_messages)