"""Offline cascade evaluation and threshold calibration.

Given stored predictions from both tiers for the same messages, replay the router under
many policies and measure what each would have cost and how often it would have been
*confidently wrong* (an automatic decision with a wrong routing action or a critical error).
Calibration picks the cheapest policy whose risk stays under a budget on the validation
split; the chosen policy is then reported once on the untouched test split.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

from claimcascade.cascade.router import Policy, Stage, decide
from claimcascade.eval.scorer import score_item
from claimcascade.extract.base import Prediction
from claimcascade.schema import ClaimExtraction


@dataclass(frozen=True)
class CascadeResult:
    policy: Policy
    n: int
    share: dict[str, float]  # fraction handled by small / large / human
    auto_action_accuracy: float  # accuracy among automatically handled messages
    auto_error_rate: float  # wrong automatic decisions / all messages
    critical_auto_errors: int
    system_action_accuracy: float  # humans assumed correct
    cost_per_1k_usd: float  # model cost + human review cost
    model_cost_per_1k_usd: float
    latency_ms_mean: float

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "policy": self.policy.to_dict()}


def simulate(
    rows: list[dict[str, Any]],
    small: dict[str, Prediction],
    large: dict[str, Prediction],
    policy: Policy,
    human_cost_usd: float,
) -> CascadeResult:
    stages: Counter[str] = Counter()
    auto_n = auto_correct = auto_wrong = critical = 0
    model_cost = human_cost = latency = 0.0
    for r in rows:
        s = small.get(r["id"])
        if s is None:
            continue
        d = decide(s, large.get(r["id"]), policy)
        stages[d.stage.value] += 1
        model_cost += d.cost_usd
        latency += d.latency_ms
        if d.stage is Stage.HUMAN:
            human_cost += human_cost_usd
            continue
        auto_n += 1
        sc = score_item(ClaimExtraction.model_validate(r["label"]), d.extraction)
        auto_correct += sc.action_correct
        auto_wrong += not sc.action_correct or sc.critical
        critical += sc.critical
    n = sum(stages.values()) or 1
    return CascadeResult(
        policy=policy,
        n=sum(stages.values()),
        share={st.value: stages[st.value] / n for st in Stage},
        auto_action_accuracy=auto_correct / auto_n if auto_n else 0.0,
        auto_error_rate=auto_wrong / n,
        critical_auto_errors=critical,
        system_action_accuracy=(auto_correct + stages[Stage.HUMAN.value]) / n,
        cost_per_1k_usd=1000 * (model_cost + human_cost) / n,
        model_cost_per_1k_usd=1000 * model_cost / n,
        latency_ms_mean=latency / n,
    )


def threshold_grid(small: dict[str, Prediction], points: int = 40) -> list[float]:
    """Candidate thresholds: quantiles of observed min-logprobs, plus accept-all/none."""
    vals = sorted(p.min_logprob for p in small.values() if p.min_logprob is not None)
    if not vals:
        return [0.0]
    qs = {vals[min(len(vals) - 1, int(i * len(vals) / points))] for i in range(points)}
    return sorted(qs | {-math.inf, 0.0})


def sweep(
    rows: list[dict[str, Any]],
    small: dict[str, Prediction],
    large: dict[str, Prediction],
    human_cost_usd: float,
) -> list[CascadeResult]:
    out = []
    for t in threshold_grid(small):
        for hod in (True, False):
            out.append(simulate(rows, small, large, Policy(t, hod), human_cost_usd))
    return out


def calibrate(results: list[CascadeResult], max_auto_error_rate: float) -> CascadeResult:
    """Cheapest policy whose automatic error rate is within budget (ties: higher accuracy)."""
    ok = [r for r in results if r.auto_error_rate <= max_auto_error_rate]
    pool = ok or [min(results, key=lambda r: r.auto_error_rate)]
    return min(pool, key=lambda r: (r.cost_per_1k_usd, -r.system_action_accuracy))


def pareto_front(results: list[CascadeResult]) -> list[CascadeResult]:
    """Policies not beaten on both cost and automatic error rate, sorted by cost."""
    front: list[CascadeResult] = []
    for r in sorted(results, key=lambda r: (r.cost_per_1k_usd, r.auto_error_rate)):
        if not front or r.auto_error_rate < front[-1].auto_error_rate:
            front.append(r)
    return front
