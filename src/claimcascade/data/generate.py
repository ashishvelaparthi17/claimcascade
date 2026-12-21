"""Teacher generation: turn scenarios into realistic intake messages with a local open model.

The model runs behind an OpenAI-compatible server (`mlx_lm.server` on Apple Silicon, vLLM on
GPUs), so generation is free and no data leaves the machine. Each draft is checked by the
quality gate immediately; failures get targeted repair instructions and another attempt.

Generation is resumable: anything already in drafts.jsonl is never requested again.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError

from claimcascade.config import Settings
from claimcascade.data.io import JsonlAppender, ids_in, read_jsonl
from claimcascade.data.prompts import (
    SYSTEM_PROMPT,
    DraftMessage,
    render_message,
    render_user_prompt,
)
from claimcascade.data.quality import check_message
from claimcascade.data.scenarios import Scenario
from claimcascade.log import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def scenarios(self) -> Path:
        return self.raw / "scenarios.jsonl"

    @property
    def drafts(self) -> Path:
        return self.raw / "drafts.jsonl"

    @property
    def failures(self) -> Path:
        return self.raw / "failures.jsonl"


class ModelServerUnavailable(RuntimeError):
    """The local model server cannot be reached; every further request would fail too."""


def pending(scenarios: Iterable[Scenario], paths: Paths) -> list[Scenario]:
    done = ids_in(paths.drafts)
    return [s for s in scenarios if s.scenario_id not in done]


LOCAL_FORMAT_HINT = (
    "\n\nReturn ONLY a JSON object with exactly two keys: "
    '"subject" (string, or null for non-email channels) and "body" (the full message text).'
)


def parse_local_draft(raw: str) -> DraftMessage:
    """Lenient parse for open models: tolerates code fences and text around the JSON."""
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no_json")
    try:
        return DraftMessage.model_validate_json(raw[start : end + 1])
    except ValidationError as e:
        raise ValueError(f"invalid_json: {e.errors()[0]['msg']}") from e


_FIELD_WORDS = {
    "policy_number": ("the policy number", "policy_number"),
    "police_report": ("the police report number", "police_report_number"),
    "email": ("the email address", "contact_email"),
    "phone": ("the callback phone number", "contact_phone"),
    "claimant_name": ("the policyholder's full name", "claimant_name"),
    "amount": ("the estimated loss amount", "estimated_loss_usd"),
}


def repair_instructions(s: Scenario, problems: list[str]) -> str:
    """Turn quality-gate reason codes into specific instructions for a rewrite."""
    t = s.truth
    lines = []
    for p in problems:
        kind, _, what = p.partition("_")
        if kind == "missing" and what in _FIELD_WORDS:
            label, attr = _FIELD_WORDS[what]
            value = getattr(t, attr)
            shown = f"${value:,}" if attr == "estimated_loss_usd" else value
            lines.append(f"- {label} is missing. Include it exactly as: {shown}")
        elif p == "missing_injury":
            lines.append(
                "- say plainly that someone was physically hurt and how (e.g. hurt "
                "their back, went to urgent care)"
            )
        elif p == "missing_no_injury":
            lines.append("- say explicitly that nobody was hurt")
        elif p == "leaked_injury_status":
            lines.append("- do not say whether anyone was or was not hurt")
        elif kind == "missing" and what == "decoy":
            lines.append(f"- mention the old, unrelated, closed claim {s.decoy_reference}")
        elif kind in {"leaked", "extra"}:
            noun = what.replace("_", " ")
            lines.append(f"- remove every {noun}: it is not on the fact sheet (MUST NOT MENTION)")
        elif p == "too_short":
            lines.append("- the message is too short; write a complete message")
        else:
            lines.append(f"- fix: {p}")
    return (
        "Your draft does not match the FACT SHEET:\n"
        + "\n".join(lines)
        + "\nRewrite the whole message with these fixes, keeping the same channel, tone and "
        'style. Return only the JSON object with "subject" and "body".'
    )


async def generate_local(
    scenarios: list[Scenario],
    paths: Paths,
    settings: Settings,
    client: httpx.AsyncClient | None = None,
    attempts_per_item: int = 4,
) -> dict[str, int]:
    """Free generation with a local open model behind an OpenAI-compatible server.

    Open models sometimes return malformed JSON or drop a required fact, so every draft is
    checked by the quality gate immediately; failures get targeted repair feedback, with up
    to `attempts_per_item` tries before the scenario is logged as a failure.
    """
    from claimcascade.extract.openai_compat import chat_completion

    todo = pending(scenarios, paths)
    log.info(
        "local.start",
        pending=len(todo),
        model=settings.large_model,
        concurrency=settings.local_concurrency,
    )
    if not todo:
        return {"ok": 0, "failed": 0}
    owns_client = client is None
    client = client or httpx.AsyncClient(
        base_url=settings.large_base_url, timeout=httpx.Timeout(settings.local_timeout_s)
    )
    sem = asyncio.Semaphore(settings.local_concurrency)

    async def one(s: Scenario) -> tuple[Scenario, dict[str, Any] | None, str | None]:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": render_user_prompt(s) + LOCAL_FORMAT_HINT},
        ]
        err = "unknown"
        tokens_in = tokens_out = 0
        async with sem:
            for attempt in range(1, attempts_per_item + 1):
                payload = {
                    "model": settings.served_model_name,
                    "messages": messages,
                    "max_tokens": 1200,
                    "temperature": settings.teacher_temperature,
                }
                try:
                    body = await chat_completion(client, payload)
                except httpx.ConnectError as e:
                    raise ModelServerUnavailable(
                        f"cannot reach local model server at {settings.large_base_url}"
                    ) from e
                except httpx.HTTPError as e:
                    err = f"http_error: {type(e).__name__}"
                    continue
                u = body.get("usage") or {}
                tokens_in += u.get("prompt_tokens", 0)
                tokens_out += u.get("completion_tokens", 0)
                choice = body["choices"][0]
                content = (choice.get("message") or {}).get("content") or ""
                if choice.get("finish_reason") == "length":
                    err = "max_tokens"
                    continue
                try:
                    draft = parse_local_draft(content)
                except ValueError as e:
                    err = str(e)
                    continue
                # Generate -> verify -> repair: run the quality gate now and, if the draft
                # breaks the fact sheet, ask the model to fix exactly what is wrong.
                problems = check_message(s, render_message(s, draft))
                if problems:
                    err = "quality: " + ",".join(problems)
                    messages = [
                        *messages,
                        {"role": "assistant", "content": content},
                        {"role": "user", "content": repair_instructions(s, problems)},
                    ]
                    continue
                return (
                    s,
                    {
                        "scenario_id": s.scenario_id,
                        "subject": draft.subject,
                        "body": draft.body,
                        "model": settings.large_model,
                        "mode": "local",
                        "attempts": attempt,
                        "usage": {"input_tokens": tokens_in, "output_tokens": tokens_out},
                        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
                    },
                    None,
                )
        return s, None, err

    ok = failed = 0
    started = time.monotonic()
    tasks = [asyncio.create_task(one(s)) for s in todo]
    try:
        with (
            JsonlAppender(paths.drafts, sync_every=5) as drafts,
            JsonlAppender(paths.failures, sync_every=1) as fails,
        ):
            for fut in asyncio.as_completed(tasks):
                s, rec, err = await fut
                if rec is not None:
                    drafts.write(rec)
                    ok += 1
                else:
                    fails.write(
                        {
                            "scenario_id": s.scenario_id,
                            "error": err,
                            "mode": "local",
                            "at": dt.datetime.now(dt.UTC).isoformat(),
                        }
                    )
                    failed += 1
                if (ok + failed) % 10 == 0:
                    elapsed = time.monotonic() - started
                    eta_min = (len(todo) - ok - failed) * elapsed / max(ok + failed, 1) / 60
                    log.info(
                        "local.progress",
                        ok=ok,
                        failed=failed,
                        remaining=len(todo) - ok - failed,
                        eta_minutes=round(eta_min, 1),
                    )
    except BaseException:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    finally:
        if owns_client:
            await client.aclose()
    log.info(
        "local.done", ok=ok, failed=failed, minutes=round((time.monotonic() - started) / 60, 1)
    )
    return {"ok": ok, "failed": failed}


def usage_report(paths: Paths, settings: Settings) -> dict[str, float]:
    """Token totals of everything generated so far, and what it would cost to self-host
    at cloud-GPU prices (on your own Mac it is $0)."""
    tot = {"messages": 0, "input_tokens": 0, "output_tokens": 0}
    for r in read_jsonl(paths.drafts):
        tot["messages"] += 1
        tot["input_tokens"] += r["usage"]["input_tokens"]
        tot["output_tokens"] += r["usage"]["output_tokens"]
    est = (tot["input_tokens"] + tot["output_tokens"]) * settings.large_price_per_mtok / 1e6
    return {**tot, "estimated_cloud_gpu_usd": round(est, 2)}
