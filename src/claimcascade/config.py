"""Typed runtime configuration, read from environment variables (prefix CLAIMCASCADE_)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CLAIMCASCADE_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")

    # Teacher model that writes synthetic claim emails.
    teacher_model: str = "claude-opus-5-5"
    teacher_effort: str = "low"
    teacher_max_tokens: int = 4000

    # Online generation: concurrent requests in flight and SDK retry budget.
    # The SDK retries 429/5xx/connection errors with backoff and honours retry-after.
    concurrency: int = Field(default=8, ge=1, le=256)
    max_retries: int = Field(default=6, ge=0)
    request_timeout_s: float = 120.0

    # USD per million tokens for the teacher model, used for cost reporting only.
    price_input_per_mtok: float = 4.0
    price_output_per_mtok: float = 20.0

    log_level: str = "INFO"
    log_json: bool = True


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
