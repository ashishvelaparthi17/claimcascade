"""Build extractors by tier name: small | large | claude."""

from __future__ import annotations

from claimcascade.config import Settings
from claimcascade.extract.base import Extractor
from claimcascade.extract.openai_compat import OpenAICompatExtractor

TIERS = ("small", "large", "claude")


def build_extractor(tier: str, settings: Settings) -> Extractor:
    if tier == "small":
        return OpenAICompatExtractor(
            "small",
            settings.small_base_url,
            settings.served_model_name,
            settings.small_price_per_mtok,
            settings.local_timeout_s,
        )
    if tier == "large":
        return OpenAICompatExtractor(
            "large",
            settings.large_base_url,
            settings.served_model_name,
            settings.large_price_per_mtok,
            settings.local_timeout_s,
        )
    if tier == "claude":
        from claimcascade.extract.frontier import ClaudeExtractor

        return ClaudeExtractor(settings)
    raise ValueError(f"unknown tier {tier!r}; expected one of {TIERS}")
