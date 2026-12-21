"""Tests for milestones 2-6 using fake model servers: free, offline, deterministic."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from claimcascade.cascade.router import Policy, Stage, decide
from claimcascade.cascade.simulate import calibrate, pareto_front, simulate, sweep
from claimcascade.config import Settings
from claimcascade.data.generate import Paths, generate_local, parse_local_draft
from claimcascade.data.io import read_jsonl, write_jsonl_atomic
from claimcascade.data.scenarios import sample_scenarios
from claimcascade.eval.report import build_report
from claimcascade.eval.runner import load_predictions, run_predictions, score_predictions
from claimcascade.eval.scorer import score_item
from claimcascade.extract.base import Prediction, parse_extraction, target_json
from claimcascade.extract.openai_compat import OpenAICompatExtractor
from claimcascade.schema import ClaimExtraction, NextAction
from claimcascade.service.app import create_app
from claimcascade.train.prepare import prepare

SCEN = sample_scenarios(seed=3, count=120)


def _rows(n: int = 120) -> list[dict[str, Any]]:
    return [
        {
            "id": s.scenario_id,
            "text": f"Received: x\n\nmessage {s.scenario_id}",
            "label": s.truth.model_dump(mode="json"),
            "meta": {"channel": s.channel.value, "hazards": [h.value for h in s.hazards]},
        }
        for s in SCEN[:n]
    ]


def _wrong(t: ClaimExtraction) -> ClaimExtraction:
    """A self-consistent but wrong answer (flips the claim flag)."""
    if t.is_claim:
        return ClaimExtraction(is_claim=False, next_action=NextAction.NOT_A_CLAIM)
    return ClaimExtraction(is_claim=True, next_action=NextAction.REQUEST_MISSING_INFO)


# ------------------------------------------------------------------ parsing and scoring


def test_parse_extraction_handles_fences_and_garbage() -> None:
    t = SCEN[0].truth
    ok, err = parse_extraction(f"```json\n{target_json(t)}\n```")
    assert ok == t and err is None
    assert parse_extraction("sorry, I can't")[1] == "no_json"
    assert parse_extraction("{oops")[1] == "no_json"
    assert parse_extraction('{"is_claim": "maybe"}')[1].startswith("schema")


def test_parse_extraction_maps_placeholder_strings_to_null() -> None:
    t = next(s.truth for s in SCEN if s.truth.is_claim and s.truth.police_report_number is None)
    obj = json.loads(target_json(t))
    obj["police_report_number"] = "null"
    obj["contact_email"] = "Not available" if t.contact_email is None else t.contact_email
    parsed, err = parse_extraction(json.dumps(obj))
    assert err is None and parsed is not None
    assert parsed.police_report_number is None
    assert parsed.contact_email == t.contact_email


def test_scorer_flags_critical_errors() -> None:
    injury = next(s.truth for s in SCEN if s.truth.next_action is NextAction.ESCALATE_INJURY)
    pred = injury.model_copy(update={"next_action": NextAction.CREATE_CLAIM})
    sc = score_item(injury, pred)
    assert sc.missed_injury and sc.false_create and not sc.action_correct
    no_policy = next(s.truth for s in SCEN if s.truth.is_claim and s.truth.policy_number is None)
    sc = score_item(no_policy, no_policy.model_copy(update={"policy_number": "AUT-99999999"}))
    assert sc.hallucinated_id
    assert score_item(injury, injury).exact
    assert not score_item(injury, None).valid


def test_phone_and_case_normalisation() -> None:
    t = next(s.truth for s in SCEN if s.truth.contact_phone and s.truth.claimant_name)
    digits = "".join(c for c in t.contact_phone if c.isdigit())
    pred = t.model_copy(update={"contact_phone": digits, "claimant_name": t.claimant_name.upper()})
    assert score_item(t, pred).exact


# ------------------------------------------------------------------ cascade


def _pred(ext: ClaimExtraction | None, conf: float | None, cost: float = 0.001) -> Prediction:
    return Prediction(ext, "m", 10.0, cost, min_logprob=conf, mean_logprob=conf)


def test_router_decisions() -> None:
    t = SCEN[0].truth
    pol = Policy(small_min_logprob=-0.5, human_on_disagreement=True)
    assert decide(_pred(t, -0.1), None, pol).stage is Stage.SMALL
    assert decide(_pred(t, -2.0), _pred(t, None), pol).stage is Stage.LARGE
    assert decide(_pred(t, -2.0), _pred(None, None), pol).stage is Stage.HUMAN
    assert decide(_pred(t, -2.0), _pred(_wrong(t), None), pol).stage is Stage.HUMAN
    lenient = Policy(-0.5, human_on_disagreement=False)
    assert decide(_pred(t, -2.0), _pred(_wrong(t), None), lenient).stage is Stage.LARGE
    inconsistent = t.model_copy(update={"is_claim": not t.is_claim})
    assert decide(_pred(inconsistent, -0.01), None, pol).stage is Stage.HUMAN


def _synthetic_preds(rows: list[dict[str, Any]]) -> tuple[dict[str, Prediction], ...]:
    """Small: confident+right 70%, unsure+right 10%, unsure+wrong 20%. Large: right 95%."""
    small, large = {}, {}
    for i, r in enumerate(rows):
        t = ClaimExtraction.model_validate(r["label"])
        if i % 10 < 7:
            small[r["id"]] = _pred(t, -0.05, 0.0001)
        elif i % 10 == 7:
            small[r["id"]] = _pred(t, -3.0, 0.0001)
        else:
            small[r["id"]] = _pred(_wrong(t), -3.0, 0.0001)
        large[r["id"]] = _pred(t if i % 20 else _wrong(t), None, 0.001)
    return small, large


def test_calibration_trades_cost_for_risk() -> None:
    rows = _rows()
    small, large = _synthetic_preds(rows)
    results = sweep(rows, small, large, human_cost_usd=4.0)
    accept_all = simulate(rows, small, large, Policy(-1e9, True), 4.0)
    assert accept_all.share["small"] == 1.0 and accept_all.auto_error_rate == pytest.approx(0.2)
    best = calibrate(results, max_auto_error_rate=0.02)
    assert best.auto_error_rate <= 0.02
    assert 0.6 < best.share["small"] < 0.8  # confident small answers kept
    front = pareto_front(results)
    assert all(a.cost_per_1k_usd <= b.cost_per_1k_usd for a, b in itertools.pairwise(front))


# ------------------------------------------------------------------ local model server


def _chat_response(content: str, logprobs: list[float] | None = None) -> dict[str, Any]:
    choice: dict[str, Any] = {
        "index": 0,
        "finish_reason": "stop",
        "message": {"role": "assistant", "content": content},
    }
    if logprobs is not None:
        choice["logprobs"] = {
            "content": [{"id": i, "logprob": lp} for i, lp in enumerate(logprobs)]
        }
    return {"choices": [choice], "usage": {"prompt_tokens": 400, "completion_tokens": 100}}


async def test_openai_compat_extractor_reads_logprobs_and_retries() -> None:
    t = SCEN[1].truth
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503)
        body = json.loads(req.content)
        assert body["logprobs"] is True and body["temperature"] == 0.0
        return httpx.Response(200, json=_chat_response(target_json(t), [-0.1, -0.5, -0.02]))

    client = httpx.AsyncClient(base_url="http://small", transport=httpx.MockTransport(handler))
    ex = OpenAICompatExtractor("small", "http://small", "default_model", 0.02, client=client)
    p = await ex.extract("hello")
    assert p.extraction == t and p.min_logprob == -0.5 and calls["n"] == 2
    assert p.cost_usd == pytest.approx(500 * 0.02 / 1e6)


async def test_openai_compat_extractor_survives_server_down() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    client = httpx.AsyncClient(base_url="http://x", transport=httpx.MockTransport(handler))
    p = await OpenAICompatExtractor("small", "http://x", "m", client=client).extract("hi")
    assert not p.valid and p.error.startswith("http_error")


def _faithful_from_prompt(prompt: str, drop: str | None = None) -> str:
    """Fake teacher: a body stating every MUST INCLUDE fact (optionally dropping one)."""
    sheet = json.loads(prompt[prompt.index("{") : prompt.rindex("}") + 1])
    facts = [f for f in sheet["MUST INCLUDE"] if not (drop and f.startswith(drop))]
    decoy = [st for st in sheet["STYLE"] if "CLM-" in st]
    body = "Hello team, writing about my situation. " + " ".join(facts + decoy)
    return json.dumps({"subject": None, "body": body})


async def test_generate_local_retries_bad_json_and_repairs(tmp_path: Path) -> None:
    scen = [s for s in SCEN if s.truth.policy_number][:6]
    seen: dict[str, int] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        msgs = json.loads(req.content)["messages"]
        prompt = msgs[1]["content"]
        seen[prompt] = seen.get(prompt, 0) + 1
        n = seen[prompt]
        if n == 1:
            return httpx.Response(200, json=_chat_response("Sure! Here's the message: {broken"))
        if n == 2:  # valid JSON but drops the policy number -> gate fails -> repair
            return httpx.Response(
                200, json=_chat_response(_faithful_from_prompt(prompt, drop="Policy number"))
            )
        assert "policy number is missing" in msgs[-1]["content"]
        return httpx.Response(200, json=_chat_response(_faithful_from_prompt(prompt)))

    client = httpx.AsyncClient(base_url="http://large", transport=httpx.MockTransport(handler))
    paths = Paths(tmp_path)
    res = await generate_local(scen, paths, Settings(local_concurrency=2), client=client)
    assert res == {"ok": 6, "failed": 0}
    recs = list(read_jsonl(paths.drafts))
    assert all(r["attempts"] == 3 and r["mode"] == "local" for r in recs)


async def test_generate_local_gives_up_after_attempts(tmp_path: Path) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        prompt = json.loads(req.content)["messages"][1]["content"]
        return httpx.Response(
            200, json=_chat_response(_faithful_from_prompt(prompt, drop="Policy number"))
        )

    scen = [s for s in SCEN if s.truth.policy_number][:2]
    client = httpx.AsyncClient(base_url="http://large", transport=httpx.MockTransport(handler))
    paths = Paths(tmp_path)
    res = await generate_local(scen, paths, Settings(), client=client, attempts_per_item=2)
    assert res == {"ok": 0, "failed": 2}
    assert "missing_policy_number" in next(read_jsonl(paths.failures))["error"]


def test_parse_local_draft() -> None:
    d = parse_local_draft('```json\n{"subject": "Hi", "body": "text"}\n```')
    assert d.subject == "Hi"
    with pytest.raises(ValueError):
        parse_local_draft("no json here")


# ------------------------------------------------------------------ runner, report, training


class FakeExtractor:
    def __init__(self, name: str, preds: dict[str, Prediction], rows: list[dict[str, Any]]):
        self.name = name
        self.by_text = {r["text"]: preds[r["id"]] for r in rows}

    async def extract(self, text: str) -> Prediction:
        return self.by_text[text]

    async def aclose(self) -> None:
        return None


async def test_runner_report_end_to_end(tmp_path: Path) -> None:
    rows = _rows()
    val, test = rows[:60], rows[60:]
    small, large = _synthetic_preds(rows)
    preds: dict[str, dict[str, dict[str, Prediction]]] = {"small": {}, "large": {}}
    for tier, src in (("small", small), ("large", large)):
        for split, rs in (("val", val), ("test", test)):
            out = tmp_path / f"{tier}_{split}.jsonl"
            await run_predictions(FakeExtractor(tier, src, rs), rs, out, concurrency=4)
            assert await run_predictions(FakeExtractor(tier, src, rs), rs, out) == 0  # resumable
            preds[tier][split] = load_predictions(out)
    assert score_predictions(test, preds["large"]["test"])["action_accuracy"] > 0.9

    summary = build_report(
        val, test, preds, tmp_path / "report", human_cost_usd=4.0, max_auto_error_rate=0.02
    )
    assert summary["cascade_policy_chosen_on"] == "val"
    for f in ("REPORT.md", "cost_vs_risk.png", "hazards.png", "summary.json"):
        assert (tmp_path / "report" / f).stat().st_size > 0


def test_prepare_writes_chat_format(tmp_path: Path) -> None:
    proc = tmp_path / "processed"
    rows = _rows(30)
    for name, rs in (("train", rows[:20]), ("val", rows[20:25]), ("test", rows[25:])):
        write_jsonl_atomic(proc / f"{name}.jsonl", rs)
    counts = prepare(proc, tmp_path / "sft")
    assert counts == {"train": 20, "valid": 5, "test": 5}
    ex = next(read_jsonl(tmp_path / "sft" / "train.jsonl"))
    roles = [m["role"] for m in ex["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert ClaimExtraction.model_validate_json(ex["messages"][2]["content"])


# ------------------------------------------------------------------ service


class SlowExtractor(FakeExtractor):
    async def extract(self, text: str) -> Prediction:
        import asyncio

        await asyncio.sleep(5)
        return await super().extract(text)


def _client(small: Any, large: Any, **overrides: Any) -> TestClient:
    settings = Settings(log_json=False, **overrides)
    return TestClient(create_app(settings, small=small, large=large))


def test_service_routes_and_reports_metrics() -> None:
    rows = _rows(20)
    small, large = _synthetic_preds(rows)
    with _client(
        FakeExtractor("small", small, rows),
        FakeExtractor("large", large, rows),
        small_min_logprob=-0.5,
    ) as c:
        assert c.get("/healthz").json() == {"status": "ok"}
        assert c.get("/readyz").status_code == 200
        stages = []
        for r in rows:
            resp = c.post(
                "/v1/intake",
                json={"text": r["text"], "message_id": r["id"]},
                headers={"x-request-id": "abc"},
            )
            assert resp.status_code == 200 and resp.headers["x-request-id"] == "abc"
            stages.append(resp.json()["stage"])
        assert {"small", "large"} <= set(stages)
        metrics = c.get("/metrics").text
        assert 'intake_requests_total{stage="small"}' in metrics
        assert c.post("/v1/intake", json={"text": ""}).status_code == 422
        assert c.post("/v1/intake", json={"text": "x" * 20_001}).status_code == 413


def test_service_fails_safe_to_human_on_deadline() -> None:
    rows = _rows(2)
    small, large = _synthetic_preds(rows)
    with _client(
        SlowExtractor("small", small, rows),
        FakeExtractor("large", large, rows),
        service_deadline_s=0.2,
    ) as c:
        body = c.post("/v1/intake", json={"text": rows[0]["text"]}).json()
        assert body["stage"] == "human" and body["reason"] == "deadline_exceeded"
        assert body["extraction"] is None
