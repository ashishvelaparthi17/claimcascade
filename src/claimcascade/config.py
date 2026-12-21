"""Typed runtime configuration, read from environment variables (prefix CLAIMCASCADE_)
or a local, git-ignored `.env` file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CLAIMCASCADE_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    runs_dir: Path = Path("runs")

    # Models served by `mlx_lm.server` (Apple Silicon) or vLLM, OpenAI-compatible.
    # Large open model: writes training messages (teacher) and is the cascade's 2nd stage.
    large_base_url: str = "http://127.0.0.1:8081"
    large_model: str = "mlx-community/Qwen2.5-7B-Instruct-4bit"
    # Small fine-tuned model: the cascade's 1st stage.
    small_base_url: str = "http://127.0.0.1:8080"
    small_model: str = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
    # Name sent in requests. mlx_lm.server maps "default_model" to the model it was started
    # with; for vLLM start it with --served-model-name default_model.
    served_model_name: str = "default_model"
    local_timeout_s: float = 300.0
    local_concurrency: int = Field(default=2, ge=1, le=64)
    # Estimated self-hosting cost per million tokens at cloud-GPU prices, for cost comparisons
    # only (on your own Mac it is $0). Defaults assume roughly 7x more compute for the large model.
    small_price_per_mtok: float = 0.02
    large_price_per_mtok: float = 0.15

    # Teacher sampling temperature (higher = more varied messages).
    teacher_temperature: float = 0.8

    # Service: routing policy (from `claimcascade cascade calibrate`), load shedding, deadline.
    policy_path: Path | None = None
    small_min_logprob: float = -1.0
    human_on_disagreement: bool = True
    service_max_inflight: int = Field(default=64, ge=1)
    service_deadline_s: float = 20.0
    max_message_chars: int = 20_000

    # Cost of one manual review by a claims handler, used in cascade economics.
    human_review_cost_usd: float = 4.0

    log_level: str = "INFO"
    log_json: bool = True


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
