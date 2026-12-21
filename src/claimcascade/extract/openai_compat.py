"""Extractor for any model behind an OpenAI-compatible chat endpoint.

Used for both local tiers of the cascade:

* small  the fine-tuned 0.5-3B model
* large  a stronger open model (e.g. Qwen 7B/14B) used as the second stage

Locally both run on `mlx_lm.server` (free, Apple Silicon); in production on vLLM (GPUs).
Both servers return per-token log-probabilities, which become the router's confidence signal.
Each model runs as its own server so the API and every model tier scale independently.
"""

from __future__ import annotations

import asyncio
import math
import time
from typing import Any

import httpx

from claimcascade.extract.base import EXTRACTION_SYSTEM_PROMPT, Prediction, parse_extraction

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


async def chat_completion(
    client: httpx.AsyncClient,
    payload: dict[str, Any],
    attempts: int = 3,
) -> dict[str, Any]:
    """POST /v1/chat/completions with retry and backoff on transient failures."""
    for attempt in range(attempts):
        try:
            resp = await client.post("/v1/chat/completions", json=payload)
            if resp.status_code in RETRYABLE_STATUS and attempt < attempts - 1:
                await asyncio.sleep(0.5 * 2**attempt)
                continue
            resp.raise_for_status()
            return resp.json()  # type: ignore[no-any-return]
        except httpx.TransportError:
            if attempt == attempts - 1:
                raise
            await asyncio.sleep(0.5 * 2**attempt)
    raise RuntimeError("unreachable")


class OpenAICompatExtractor:
    def __init__(
        self,
        name: str,
        base_url: str,
        model: str,
        price_per_mtok: float = 0.0,
        timeout_s: float = 120.0,
        max_connections: int = 16,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self.price_per_mtok = price_per_mtok
        self._client = client or httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(timeout_s),
            limits=httpx.Limits(max_connections=max_connections),
        )

    async def extract(self, text: str) -> Prediction:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
            "max_tokens": 512,
            "temperature": 0.0,
            "logprobs": True,
        }
        started = time.perf_counter()
        try:
            body = await chat_completion(self._client, payload)
        except (httpx.HTTPError, ValueError) as e:
            return Prediction(
                None,
                self.name,
                (time.perf_counter() - started) * 1000,
                0.0,
                error=f"http_error: {type(e).__name__}",
            )
        latency = (time.perf_counter() - started) * 1000

        choice = body["choices"][0]
        raw = (choice.get("message") or {}).get("content") or ""
        usage = body.get("usage") or {}
        tokens = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
        lps = [
            t["logprob"]
            for t in ((choice.get("logprobs") or {}).get("content") or [])
            if isinstance(t, dict)
            and isinstance(t.get("logprob"), (int, float))
            and math.isfinite(t["logprob"])
        ]
        extraction, err = parse_extraction(raw)
        if choice.get("finish_reason") == "length":
            extraction, err = None, "max_tokens"
        return Prediction(
            extraction,
            self.name,
            latency,
            tokens * self.price_per_mtok / 1e6,
            error=err,
            raw=raw,
            mean_logprob=sum(lps) / len(lps) if lps else None,
            min_logprob=min(lps) if lps else None,
        )

    async def ready(self, timeout_s: float = 2.0) -> bool:
        """True if the model server answers. Used by the service's readiness probe."""
        try:
            resp = await self._client.get("/v1/models", timeout=timeout_s)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def aclose(self) -> None:
        await self._client.aclose()
