"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the FastAPI backend and playground modules."""

    app_name: str = "AI Engineering Playground"
    app_version: str = "0.1.0"
    backend_url: str = "http://127.0.0.1:8000"
    default_tokenizer_encoding: str = "cl100k_base"
    embedding_model_name: str = "all-MiniLM-L6-v2"

    # Optional LLM configuration (used in Stage 5; never expose secrets in responses/logs)
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
