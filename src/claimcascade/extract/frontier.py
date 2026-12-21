"""Frontier-model extractor (Claude) with structured outputs."""

from __future__ import annotations

import time
from typing import Any

import anthropic

from claimcascade.config import Settings
from claimcascade.extract.base import (
    EXTRACTION_JSON_SCHEMA,
    EXTRACTION_SYSTEM_PROMPT,
    Prediction,
    parse_extraction,
)

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeExtractor:
    """Calls Claude with a JSON schema so the output is always well-formed JSON."""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.settings = settings
        self.name = settings.frontier_model
        self._client = client or anthropic.AsyncAnthropic(
            api_key=settings.api_key(),
            max_retries=settings.max_retries,
            timeout=settings.request_timeout_s,
        )

    def _cost(self, usage: Any) -> float:
        s = self.settings
        pin, pout = s.frontier_price_input_per_mtok / 1e6, s.frontier_price_output_per_mtok / 1e6
        cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
        cache_write = getattr(usage, "cache_creation_input_tokens", 0) or 0
        return float(
            usage.input_tokens * pin
            + usage.output_tokens * pout
            + cache_read * pin * 0.1
            + cache_write * pin * 1.25
        )

    async def extract(self, text: str) -> Prediction:
        started = time.perf_counter()
        try:
            msg = await self._client.beta.messages.create(  # type: ignore[call-overload]
                model=self.settings.frontier_model,
                max_tokens=4000,
                system=[
                    {
                        "type": "text",
                        "text": EXTRACTION_SYSTEM_PROMPT,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                messages=[{"role": "user", "content": text}],
                output_config={
                    "effort": self.settings.frontier_effort,
                    "format": {"type": "json_schema", "schema": EXTRACTION_JSON_SCHEMA},
                },
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
        except (
            anthropic.AuthenticationError,
            anthropic.PermissionDeniedError,
            anthropic.NotFoundError,
        ):
            raise
        except anthropic.APIError as e:
            return Prediction(
                None,
                self.name,
                (time.perf_counter() - started) * 1000,
                0.0,
                error=f"api_error: {type(e).__name__}",
            )

        latency = (time.perf_counter() - started) * 1000
        cost = self._cost(msg.usage)
        if msg.stop_reason == "refusal":
            return Prediction(None, self.name, latency, cost, error="refusal")
        raw = "".join(b.text for b in msg.content if b.type == "text")
        extraction, err = parse_extraction(raw)
        return Prediction(extraction, msg.model, latency, cost, error=err, raw=raw)

    async def aclose(self) -> None:
        await self._client.close()
