"""
Application configuration.

Settings are loaded from environment variables (and a local .env file, if
present) using pydantic-settings. This keeps configuration centralized and
type-checked instead of scattered os.environ.get() calls across the codebase.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central application settings.

    New settings should be added here as later phases introduce them
    (database URLs, vector store config, LLM provider keys, etc.).
    """

    # General app metadata
    app_name: str = "NexusAI"
    app_version: str = "0.1.0"
    environment: str = "local"  # local | dev | staging | prod
    debug: bool = True

    # API
    api_v1_prefix: str = "/api/v1"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance.

    Using lru_cache avoids re-reading/re-parsing the environment on every
    call while still allowing FastAPI's dependency-injection system to
    override it easily in tests.
    """
    return Settings()
