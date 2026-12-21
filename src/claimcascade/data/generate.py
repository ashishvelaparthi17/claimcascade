"""Teacher generation: turn scenarios into realistic intake messages.

Two execution modes share one request builder:

* online  - AsyncAnthropic with bounded concurrency. The SDK retries 429/5xx/connection
            errors with exponential backoff and honours `retry-after`; we add a
            concurrency cap so a large run never floods the rate limit.
* batch   - Message Batches API: 50% cheaper, asynchronous, best for 1k+ messages.
            Submitted batch ids are checkpointed to disk so `collect` can run later,
            from another process, or after a crash.

Both modes are resumable: anything already in drafts.jsonl is never requested again.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anthropic
import httpx
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from pydantic import ValidationError

from claimcascade.config import Settings
from claimcascade.data.io import JsonlAppender, ids_in, read_jsonl, write_json_atomic
from claimcascade.data.prompts import (
    DRAFT_JSON_SCHEMA,
    SYSTEM_PROMPT,
    DraftMessage,
    render_message,
    render_user_prompt,
)
from claimcascade.data.quality import check_message
from claimcascade.data.scenarios import Scenario
from claimcascade.log import get_logger

log = get_logger(__name__)

BATCH_CHUNK = 5_000  # requests per batch (API limit is 100k / 256 MB)
FALLBACK_BETA = "server-side-fallback-2026-07-01"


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

    @property
    def batches(self) -> Path:
        return self.raw / "batches.json"


class FatalAPIError(RuntimeError):
    """An error every subsequent request would also hit (bad key, unknown model)."""


def request_params(s: Scenario, settings: Settings) -> dict[str, Any]:
    return {
        "model": settings.teacher_model,
        "max_tokens": settings.teacher_max_tokens,
        "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": render_user_prompt(s)}],
        "output_config": {
            "effort": settings.teacher_effort,
            "format": {"type": "json_schema", "schema": DRAFT_JSON_SCHEMA},
        },
    }


def parse_message(message: Any) -> DraftMessage:
    """Validate a teacher response. Raises ValueError with a reason on any problem."""
    if message.stop_reason == "refusal":
        raise ValueError("refusal")
    if message.stop_reason == "max_tokens":
        raise ValueError("max_tokens")
    text = "".join(b.text for b in message.content if b.type == "text")
    try:
        return DraftMessage.model_validate_json(text)
    except ValidationError as e:
        raise ValueError(f"invalid_json: {e.errors()[0]['msg']}") from e


def _draft_record(s_id: str, draft: DraftMessage, message: Any, mode: str) -> dict[str, Any]:
    u = message.usage
    return {
        "scenario_id": s_id,
        "subject": draft.subject,
        "body": draft.body,
        "model": message.model,
        "mode": mode,
        "usage": {
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,
            "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
            "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
        },
        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
    }


def pending(scenarios: Iterable[Scenario], paths: Paths) -> list[Scenario]:
    done = ids_in(paths.drafts)
    return [s for s in scenarios if s.scenario_id not in done]


# --------------------------------------------------------------------------- online


async def generate_online(
    scenarios: list[Scenario],
    paths: Paths,
    settings: Settings,
    client: anthropic.AsyncAnthropic | None = None,
) -> dict[str, int]:
    todo = pending(scenarios, paths)
    log.info(
        "online.start", total=len(scenarios), pending=len(todo), concurrency=settings.concurrency
    )
    if not todo:
        return {"ok": 0, "failed": 0}

    client = client or anthropic.AsyncAnthropic(
        api_key=settings.api_key(),
        max_retries=settings.max_retries,
        timeout=settings.request_timeout_s,
    )
    sem = asyncio.Semaphore(settings.concurrency)

    async def one(s: Scenario) -> tuple[Scenario, Any, str | None]:
        async with sem:
            try:
                msg = await client.beta.messages.create(
                    **request_params(s, settings),
                    betas=[FALLBACK_BETA],
                    fallbacks="default",
                )
            except (
                anthropic.AuthenticationError,
                anthropic.PermissionDeniedError,
                anthropic.NotFoundError,
            ) as e:
                raise FatalAPIError(f"{type(e).__name__}: {e.message}") from e
            except anthropic.BadRequestError as e:
                return s, None, f"bad_request: {e.message}"
            except anthropic.RateLimitError:
                return s, None, "rate_limited_after_retries"
            except anthropic.APIStatusError as e:
                return s, None, f"api_status_{e.status_code}"
            except anthropic.APIConnectionError:
                return s, None, "connection_error"
            return s, msg, None

    ok = failed = 0
    started = time.monotonic()
    tasks = [asyncio.create_task(one(s)) for s in todo]
    try:
        with (
            JsonlAppender(paths.drafts) as drafts,
            JsonlAppender(paths.failures, sync_every=1) as fails,
        ):
            for fut in asyncio.as_completed(tasks):
                s, msg, err = await fut
                if err is None:
                    try:
                        drafts.write(
                            _draft_record(s.scenario_id, parse_message(msg), msg, "online")
                        )
                        ok += 1
                    except ValueError as e:
                        err = str(e)
                if err is not None:
                    fails.write(
                        {
                            "scenario_id": s.scenario_id,
                            "error": err,
                            "mode": "online",
                            "at": dt.datetime.now(dt.UTC).isoformat(),
                        }
                    )
                    failed += 1
                if (ok + failed) % 100 == 0:
                    rate = (ok + failed) / max(time.monotonic() - started, 1e-6)
                    log.info(
                        "online.progress",
                        ok=ok,
                        failed=failed,
                        remaining=len(todo) - ok - failed,
                        per_sec=round(rate, 2),
                    )
    except BaseException:
        # Fatal API error or Ctrl-C: stop in-flight work; finished drafts are already on disk.
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    log.info("online.done", ok=ok, failed=failed, seconds=round(time.monotonic() - started, 1))
    return {"ok": ok, "failed": failed}


# --------------------------------------------------------------------------- local (free)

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
                    raise FatalAPIError(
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
                        "usage": {
                            "input_tokens": tokens_in,
                            "output_tokens": tokens_out,
                            "cache_read_input_tokens": 0,
                            "cache_creation_input_tokens": 0,
                        },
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


# --------------------------------------------------------------------------- batch


def _load_batch_state(paths: Paths) -> dict[str, Any]:
    import json

    if paths.batches.exists():
        return json.loads(paths.batches.read_text(encoding="utf-8"))  # type: ignore[no-any-return]
    return {"batches": {}}


def submit_batches(
    scenarios: list[Scenario],
    paths: Paths,
    settings: Settings,
    client: anthropic.Anthropic | None = None,
) -> list[str]:
    """Submit every pending scenario not already in an in-flight batch. Returns new batch ids."""
    state = _load_batch_state(paths)
    in_flight = {
        sid for b in state["batches"].values() if not b["collected"] for sid in b["scenario_ids"]
    }
    todo = [s for s in pending(scenarios, paths) if s.scenario_id not in in_flight]
    log.info("batch.submit.start", pending=len(todo), in_flight=len(in_flight))
    client = client or anthropic.Anthropic(
        api_key=settings.api_key(), max_retries=settings.max_retries
    )

    new_ids: list[str] = []
    for i in range(0, len(todo), BATCH_CHUNK):
        chunk = todo[i : i + BATCH_CHUNK]
        batch = client.messages.batches.create(
            requests=[
                Request(
                    custom_id=s.scenario_id,
                    params=MessageCreateParamsNonStreaming(**request_params(s, settings)),  # type: ignore[typeddict-item]
                )
                for s in chunk
            ]
        )
        state["batches"][batch.id] = {
            "scenario_ids": [s.scenario_id for s in chunk],
            "submitted_at": dt.datetime.now(dt.UTC).isoformat(),
            "collected": False,
        }
        write_json_atomic(paths.batches, state)  # checkpoint after every batch
        new_ids.append(batch.id)
        log.info("batch.submitted", batch_id=batch.id, size=len(chunk))
    return new_ids


def collect_batches(
    paths: Paths,
    settings: Settings,
    client: anthropic.Anthropic | None = None,
    wait: bool = False,
    poll_s: float = 60.0,
) -> dict[str, int]:
    """Download results of finished batches. Expired/errored items are logged as failures
    and become eligible for resubmission on the next `submit`."""
    state = _load_batch_state(paths)
    client = client or anthropic.Anthropic(
        api_key=settings.api_key(), max_retries=settings.max_retries
    )
    totals = {"ok": 0, "failed": 0, "still_running": 0}
    done = ids_in(paths.drafts)

    with JsonlAppender(paths.drafts) as drafts, JsonlAppender(paths.failures) as fails:
        for batch_id, info in state["batches"].items():
            if info["collected"]:
                continue
            batch = client.messages.batches.retrieve(batch_id)
            while wait and batch.processing_status != "ended":
                log.info(
                    "batch.waiting",
                    batch_id=batch_id,
                    status=batch.processing_status,
                    processing=batch.request_counts.processing,
                )
                time.sleep(poll_s)
                batch = client.messages.batches.retrieve(batch_id)
            if batch.processing_status != "ended":
                totals["still_running"] += 1
                continue

            for res in client.messages.batches.results(batch_id):
                if res.custom_id in done:
                    continue
                err: str | None = None
                if res.result.type == "succeeded":
                    msg = res.result.message
                    try:
                        drafts.write(_draft_record(res.custom_id, parse_message(msg), msg, "batch"))
                        done.add(res.custom_id)
                        totals["ok"] += 1
                    except ValueError as e:
                        err = str(e)
                elif res.result.type == "errored":
                    err = f"batch_errored: {res.result.error.error.type}"
                else:
                    err = f"batch_{res.result.type}"
                if err is not None:
                    fails.write(
                        {
                            "scenario_id": res.custom_id,
                            "error": err,
                            "mode": "batch",
                            "batch_id": batch_id,
                            "at": dt.datetime.now(dt.UTC).isoformat(),
                        }
                    )
                    totals["failed"] += 1

            drafts.sync()
            info["collected"] = True
            write_json_atomic(paths.batches, state)
            log.info("batch.collected", batch_id=batch_id)
    log.info("batch.collect.done", **totals)
    return totals


# --------------------------------------------------------------------------- cost report


def usage_report(paths: Paths, settings: Settings) -> dict[str, float]:
    """Token totals and estimated USD cost of everything generated so far.

    Cache reads are billed at 10% and cache writes at 125% of the input price;
    batch requests at 50%.
    """
    tot = {"messages": 0, "input_tokens": 0, "output_tokens": 0, "cache_read": 0, "cache_write": 0}
    cost = 0.0
    pin, pout = settings.price_input_per_mtok / 1e6, settings.price_output_per_mtok / 1e6
    for r in read_jsonl(paths.drafts):
        u = r["usage"]
        tot["messages"] += 1
        tot["input_tokens"] += u["input_tokens"]
        tot["output_tokens"] += u["output_tokens"]
        tot["cache_read"] += u["cache_read_input_tokens"]
        tot["cache_write"] += u["cache_creation_input_tokens"]
        if r.get("mode") == "local":
            cost += (u["input_tokens"] + u["output_tokens"]) * settings.large_price_per_mtok / 1e6
            continue
        c = (
            u["input_tokens"] * pin
            + u["output_tokens"] * pout
            + u["cache_read_input_tokens"] * pin * 0.1
            + u["cache_creation_input_tokens"] * pin * 1.25
        )
        cost += c * (0.5 if r.get("mode") == "batch" else 1.0)
    return {**tot, "estimated_usd": round(cost, 2)}
