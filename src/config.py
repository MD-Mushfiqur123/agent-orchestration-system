"""Configuration management for the Agent Orchestration System."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # --- LLM Providers ---
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    anthropic_api_key: str | None = Field(default=None, alias="ANTHROPIC_API_KEY")

    default_llm_provider: Literal["openai", "anthropic"] = Field(
        default="openai", alias="DEFAULT_LLM_PROVIDER"
    )
    reviewer_llm_provider: Literal["openai", "anthropic"] = Field(
        default="anthropic", alias="REVIEWER_LLM_PROVIDER"
    )

    supervisor_model: str = Field(default="gpt-4o-mini", alias="SUPERVISOR_MODEL")
    researcher_model: str = Field(default="gpt-4o-mini", alias="RESEARCHER_MODEL")
    analyst_model: str = Field(default="gpt-4o-mini", alias="ANALYST_MODEL")
    ops_model: str = Field(default="gpt-4o-mini", alias="OPS_MODEL")
    writer_model: str = Field(default="gpt-4o-mini", alias="WRITER_MODEL")
    reviewer_model: str = Field(
        default="claude-3-haiku-20240307", alias="REVIEWER_MODEL"
    )
    embedding_model: str = Field(
        default="text-embedding-3-small", alias="EMBEDDING_MODEL"
    )

    # --- Database ---
    database_url: str = Field(
        default="postgresql://postgres:password@localhost:5432/agent_orchestrator",
        alias="DATABASE_URL",
    )

    @property
    def database_url_for_psycopg(self) -> str:
        """Return a psycopg-compatible URL (strip SQLAlchemy dialect prefix)."""
        url = self.database_url
        if url.startswith("postgresql+psycopg://"):
            url = "postgresql://" + url[len("postgresql+psycopg://"):]
        return url

    # --- ChromaDB ---
    chroma_mode: Literal["persistent", "http", "ephemeral"] = Field(
        default="persistent", alias="CHROMA_MODE"
    )
    chroma_persist_directory: str = Field(
        default="./data/chroma_db", alias="CHROMA_PERSIST_DIRECTORY"
    )
    chroma_host: str = Field(default="localhost", alias="CHROMA_HOST")
    chroma_port: int = Field(default=8000, alias="CHROMA_PORT")

    # --- Queue ---
    redis_url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")

    # --- System ---
    app_name: str = Field(default="agent-orchestration-system", alias="APP_NAME")
    debug: bool = Field(default=False, alias="DEBUG")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # --- Human-in-the-Loop ---
    refund_auto_approve_limit: float = Field(
        default=100.00, alias="REFUND_AUTO_APPROVE_LIMIT"
    )
    enable_hitl: bool = Field(default=True, alias="ENABLE_HITL")

    # --- Memory ---
    memory_importance_decay_days: int = Field(
        default=30, alias="MEMORY_IMPORTANCE_DECAY_DAYS"
    )
    memory_consolidation_threshold: float = Field(
        default=0.85, alias="MEMORY_CONSOLIDATION_THRESHOLD"
    )
    max_revision_cycles: int = Field(default=2, alias="MAX_REVISION_CYCLES")
    max_delegations: int = Field(default=10, alias="MAX_DELEGATIONS")

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
        "extra": "ignore",
    }


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()


settings = get_settings()