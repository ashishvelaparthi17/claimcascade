"""Generation tests against fake clients: no network, no cost."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2 as httpx
import pytest

from claimcascade.config import Settings
from claimcascade.data.build import build_dataset
from claimcascade.data.generate import (
    FatalAPIError,
    Paths,
    collect_batches,
    generate_online,
    parse_message,
    submit_batches,
    usage_report,
)
from claimcascade.data.io import ids_in, read_jsonl, write_jsonl_atomic
from claimcascade.data.scenarios import Scenario, sample_scenarios


def _msg(body: str, stop_reason: str = "end_turn", subject: str | None = "Claim") -> Any:
    return SimpleNamespace(
        stop_reason=stop_reason,
        model="claude-opus-5-5",
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=json.dumps({"subject": subject, "body": body})),
        ],
        usage=SimpleNamespace(
            input_tokens=500,
            output_tokens=300,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
    )


def _faithful_body(s: Scenario) -> str:
    t = s.truth
    bits = [f"This is {t.claimant_name}, writing about something that happened."]
    for v in (t.policy_number, t.contact_phone, t.contact_email, t.police_report_number):
        if v:
            bits.append(f"Ref: {v}.")
    if t.estimated_loss_usd is not None:
        bits.append(f"Roughly ${t.estimated_loss_usd:,}.")
    if s.decoy_reference:
        bits.append(f"Old claim {s.decoy_reference} is closed and unrelated.")
    bits.append(f"(unique {s.scenario_id} " + " ".join(s.scenario_id) + ")")
    return " ".join(bits)


class FakeAsyncMessages:
    def __init__(self, by_id: dict[str, Scenario], fail_ids: set[str] = frozenset()) -> None:  # type: ignore[assignment]
        self.by_prompt = {s.truth.claimant_name: s for s in by_id.values()}
        self.fail_ids = fail_ids
        self.calls = 0

    async def create(self, **kw: Any) -> Any:
        self.calls += 1
        assert kw["betas"] and kw["fallbacks"] == "default"
        assert kw["output_config"]["format"]["type"] == "json_schema"
        prompt = kw["messages"][0]["content"]
        s = next(s for n, s in self.by_prompt.items() if n in prompt)
        if s.scenario_id in self.fail_ids:
            return _msg("x", stop_reason="refusal")
        return _msg(_faithful_body(s))


def _fake_async_client(msgs: FakeAsyncMessages) -> Any:
    return SimpleNamespace(beta=SimpleNamespace(messages=msgs))


@pytest.fixture
def setup(tmp_path):  # type: ignore[no-untyped-def]
    scenarios = sample_scenarios(seed=11, count=30)
    paths = Paths(tmp_path)
    write_jsonl_atomic(paths.scenarios, (s.model_dump(mode="json") for s in scenarios))
    return scenarios, paths, Settings(concurrency=4)


async def test_online_generates_resumes_and_logs_failures(setup) -> None:  # type: ignore[no-untyped-def]
    scenarios, paths, settings = setup
    bad = {scenarios[0].scenario_id}
    msgs = FakeAsyncMessages({s.scenario_id: s for s in scenarios}, fail_ids=bad)

    res = await generate_online(scenarios, paths, settings, client=_fake_async_client(msgs))
    assert res == {"ok": 29, "failed": 1}
    assert ids_in(paths.failures) == bad
    assert next(read_jsonl(paths.failures))["error"] == "refusal"

    # Second run only retries what is missing.
    msgs.fail_ids = set()
    msgs.calls = 0
    res = await generate_online(scenarios, paths, settings, client=_fake_async_client(msgs))
    assert res == {"ok": 1, "failed": 0} and msgs.calls == 1
    assert len(ids_in(paths.drafts)) == 30


async def test_online_aborts_on_fatal_auth_error(setup) -> None:  # type: ignore[no-untyped-def]
    scenarios, paths, settings = setup
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")

    class Unauthorized:
        async def create(self, **kw: Any) -> Any:
            raise anthropic.AuthenticationError(
                "bad key", response=httpx.Response(401, request=req), body=None
            )

    with pytest.raises(FatalAPIError):
        await generate_online(scenarios, paths, settings, client=_fake_async_client(Unauthorized()))


def test_parse_message_rejects_bad_outputs() -> None:
    with pytest.raises(ValueError, match="refusal"):
        parse_message(_msg("x", stop_reason="refusal"))
    with pytest.raises(ValueError, match="max_tokens"):
        parse_message(_msg("x", stop_reason="max_tokens"))
    broken = _msg("x")
    broken.content[1].text = "{not json"
    with pytest.raises(ValueError, match="invalid_json"):
        parse_message(broken)


class FakeBatches:
    def __init__(self, by_id: dict[str, Scenario]) -> None:
        self.by_id = by_id
        self.created: dict[str, list[str]] = {}
        self.status = "in_progress"

    def create(self, requests: list[Any]) -> Any:
        bid = f"msgbatch_{len(self.created)}"
        self.created[bid] = [r["custom_id"] for r in requests]
        return SimpleNamespace(id=bid)

    def retrieve(self, bid: str) -> Any:
        return SimpleNamespace(
            processing_status=self.status, request_counts=SimpleNamespace(processing=1)
        )

    def results(self, bid: str) -> list[Any]:
        out = []
        for i, sid in enumerate(self.created[bid]):
            if i == 0:
                out.append(SimpleNamespace(custom_id=sid, result=SimpleNamespace(type="expired")))
            else:
                out.append(
                    SimpleNamespace(
                        custom_id=sid,
                        result=SimpleNamespace(
                            type="succeeded", message=_msg(_faithful_body(self.by_id[sid]))
                        ),
                    )
                )
        return out


def test_batch_submit_collect_and_resubmit(setup, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    scenarios, paths, settings = setup
    import claimcascade.data.generate as gen

    monkeypatch.setattr(gen, "BATCH_CHUNK", 20)
    fb = FakeBatches({s.scenario_id: s for s in scenarios})
    client = SimpleNamespace(messages=SimpleNamespace(batches=fb))

    assert len(submit_batches(scenarios, paths, settings, client=client)) == 2  # 20 + 10
    assert submit_batches(scenarios, paths, settings, client=client) == []  # all in flight

    assert collect_batches(paths, settings, client=client)["still_running"] == 2
    fb.status = "ended"
    totals = collect_batches(paths, settings, client=client)
    assert totals == {"ok": 28, "failed": 2, "still_running": 0}

    # The two expired items are resubmitted, nothing else.
    new = submit_batches(scenarios, paths, settings, client=client)
    assert len(new) == 1 and len(fb.created[new[0]]) == 2

    usage = usage_report(paths, settings)
    assert usage["messages"] == 28
    assert usage["estimated_usd"] == pytest.approx(28 * (500 * 4 + 300 * 20) / 1e6 * 0.5, abs=0.01)


async def test_build_produces_clean_splits(setup) -> None:  # type: ignore[no-untyped-def]
    scenarios, paths, settings = setup
    msgs = FakeAsyncMessages({s.scenario_id: s for s in scenarios})
    await generate_online(scenarios, paths, settings, client=_fake_async_client(msgs))
    report = build_dataset(paths)
    assert report["kept"] + report["rejected"] == 30
    assert sum(report["split_sizes"].values()) == report["kept"]
    row = next(read_jsonl(paths.root / "processed" / "train.jsonl"))
    assert row["text"].startswith("Received: ")
    assert set(row["label"]) >= {"is_claim", "next_action", "policy_number"}
