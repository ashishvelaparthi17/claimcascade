"""Local generation and dataset build, against a fake model server: free and offline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from claimcascade.config import Settings
from claimcascade.data.build import build_dataset
from claimcascade.data.generate import (
    ModelServerUnavailable,
    Paths,
    generate_local,
    usage_report,
)
from claimcascade.data.io import ids_in, read_jsonl, write_jsonl_atomic
from claimcascade.data.scenarios import Scenario, sample_scenarios


def _faithful_body(s: Scenario) -> str:
    """A message stating exactly the facts on the scenario's fact sheet."""
    t = s.truth
    bits = [f"This is {t.claimant_name}, writing about something that happened."]
    if t.incident_date:
        bits.append(f"It happened on {t.incident_date:%B %d}.")
    for v in (t.policy_number, t.contact_phone, t.contact_email, t.police_report_number):
        if v:
            bits.append(f"Ref: {v}.")
    if t.estimated_loss_usd is not None:
        bits.append(f"Roughly ${t.estimated_loss_usd:,}.")
    if t.injuries_reported is True:
        bits.append("My passenger was hurt and went to urgent care.")
    elif t.injuries_reported is False:
        bits.append("Nobody was hurt.")
    if s.decoy_reference:
        bits.append(f"Old claim {s.decoy_reference} is closed and unrelated.")
    bits.append(f"(unique {s.scenario_id} " + " ".join(s.scenario_id) + ")")
    return " ".join(bits)


def _fake_server(scenarios: list[Scenario], fail_names: set[str] = frozenset()) -> Any:  # type: ignore[assignment]
    by_name = {s.truth.claimant_name: s for s in scenarios}
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        prompt = json.loads(req.content)["messages"][1]["content"]
        s = next(s for name, s in by_name.items() if name in prompt)
        content = (
            "sorry, I cannot do that"
            if s.truth.claimant_name in fail_names
            else json.dumps({"subject": None, "body": _faithful_body(s)})
        )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content},
                    }
                ],
                "usage": {"prompt_tokens": 500, "completion_tokens": 300},
            },
        )

    client = httpx.AsyncClient(base_url="http://large", transport=httpx.MockTransport(handler))
    return client, calls


@pytest.fixture
def setup(tmp_path: Path) -> tuple[list[Scenario], Paths, Settings]:
    scenarios = sample_scenarios(seed=11, count=30)
    paths = Paths(tmp_path)
    write_jsonl_atomic(paths.scenarios, (s.model_dump(mode="json") for s in scenarios))
    return scenarios, paths, Settings(local_concurrency=4)


async def test_generates_resumes_and_logs_failures(setup) -> None:  # type: ignore[no-untyped-def]
    scenarios, paths, settings = setup
    bad = scenarios[0]
    client, _ = _fake_server(scenarios, fail_names={bad.truth.claimant_name})
    res = await generate_local(scenarios, paths, settings, client=client, attempts_per_item=2)
    assert res == {"ok": 29, "failed": 1}
    assert ids_in(paths.failures) == {bad.scenario_id}

    # A second run only requests what is still missing.
    client, calls = _fake_server(scenarios)
    res = await generate_local(scenarios, paths, settings, client=client)
    assert res == {"ok": 1, "failed": 0} and calls["n"] == 1
    assert len(ids_in(paths.drafts)) == 30


async def test_unreachable_server_stops_the_run(setup) -> None:  # type: ignore[no-untyped-def]
    scenarios, paths, settings = setup

    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    client = httpx.AsyncClient(base_url="http://large", transport=httpx.MockTransport(handler))
    with pytest.raises(ModelServerUnavailable):
        await generate_local(scenarios, paths, settings, client=client)


async def test_build_and_usage(setup) -> None:  # type: ignore[no-untyped-def]
    scenarios, paths, settings = setup
    client, _ = _fake_server(scenarios)
    await generate_local(scenarios, paths, settings, client=client)

    report = build_dataset(paths)
    assert report["kept"] == 30 and report["rejected"] == 0
    assert sum(report["split_sizes"].values()) == 30
    row = next(read_jsonl(paths.root / "processed" / "train.jsonl"))
    assert row["text"].startswith("Received: ")
    assert set(row["label"]) >= {"is_claim", "next_action", "policy_number"}

    usage = usage_report(paths, settings)
    assert usage["messages"] == 30 and usage["output_tokens"] == 30 * 300
