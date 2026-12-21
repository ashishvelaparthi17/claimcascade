"""Field-level scoring and error taxonomy.

Beyond accuracy, the scorer counts the errors that actually hurt an insurer:

* missed_injury     an injury that is not escalated (safety and legal exposure)
* false_create      a claim opened although information is missing or it isn't a claim
* hallucinated_id   a policy/report number, phone or email that is not in the message
"""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from claimcascade.schema import ClaimExtraction, NextAction

FIELDS: tuple[str, ...] = (
    "is_claim",
    "line_of_business",
    "policy_number",
    "claimant_name",
    "contact_phone",
    "contact_email",
    "incident_date",
    "incident_type",
    "incident_city",
    "incident_state",
    "injuries_reported",
    "police_report_number",
    "estimated_loss_usd",
    "next_action",
)
ID_FIELDS: tuple[str, ...] = (
    "policy_number",
    "police_report_number",
    "contact_phone",
    "contact_email",
)


def _norm(field: str, value: Any) -> Any:
    if value is None:
        return None
    if field == "contact_phone":
        return re.sub(r"\D", "", str(value))
    if field in {"policy_number", "police_report_number", "incident_state"}:
        return str(value).strip().upper()
    if isinstance(value, str):
        return re.sub(r"\s+", " ", value).strip().casefold()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "value"):
        return value.value
    return value


@dataclass(frozen=True)
class ItemScore:
    valid: bool
    field_correct: dict[str, bool]
    action_correct: bool
    exact: bool
    missed_injury: bool
    false_create: bool
    hallucinated_id: bool

    @property
    def critical(self) -> bool:
        return self.missed_injury or self.false_create or self.hallucinated_id


def score_item(truth: ClaimExtraction, pred: ClaimExtraction | None) -> ItemScore:
    if pred is None:
        return ItemScore(
            valid=False,
            field_correct=dict.fromkeys(FIELDS, False),
            action_correct=False,
            exact=False,
            missed_injury=truth.next_action is NextAction.ESCALATE_INJURY,
            false_create=False,
            hallucinated_id=False,
        )
    fc = {f: _norm(f, getattr(truth, f)) == _norm(f, getattr(pred, f)) for f in FIELDS}
    return ItemScore(
        valid=True,
        field_correct=fc,
        action_correct=fc["next_action"],
        exact=all(fc.values()),
        missed_injury=truth.next_action is NextAction.ESCALATE_INJURY
        and pred.next_action is not NextAction.ESCALATE_INJURY,
        false_create=pred.next_action is NextAction.CREATE_CLAIM
        and truth.next_action is not NextAction.CREATE_CLAIM,
        hallucinated_id=any(
            getattr(truth, f) is None and getattr(pred, f) is not None for f in ID_FIELDS
        ),
    )


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1]


def aggregate(
    items: Iterable[tuple[ItemScore, dict[str, Any]]],
    costs: list[float] | None = None,
    latencies_ms: list[float] | None = None,
) -> dict[str, Any]:
    """Aggregate item scores. `meta` per item may carry hazards/channel for breakdowns."""
    items = list(items)
    n = len(items) or 1
    out: dict[str, Any] = {
        "n": len(items),
        "valid_rate": sum(s.valid for s, _ in items) / n,
        "exact_match": sum(s.exact for s, _ in items) / n,
        "action_accuracy": sum(s.action_correct for s, _ in items) / n,
        "critical_error_rate": sum(s.critical for s, _ in items) / n,
        "missed_injury": sum(s.missed_injury for s, _ in items),
        "false_create": sum(s.false_create for s, _ in items),
        "hallucinated_id": sum(s.hallucinated_id for s, _ in items),
        "field_accuracy": {f: sum(s.field_correct[f] for s, _ in items) / n for f in FIELDS},
    }
    by_hazard: dict[str, list[bool]] = defaultdict(list)
    by_channel: dict[str, list[bool]] = defaultdict(list)
    for s, meta in items:
        for h in meta.get("hazards") or ["none"]:
            by_hazard[h].append(s.action_correct)
        by_channel[meta.get("channel", "unknown")].append(s.action_correct)
    out["action_accuracy_by_hazard"] = {k: sum(v) / len(v) for k, v in sorted(by_hazard.items())}
    out["action_accuracy_by_channel"] = {k: sum(v) / len(v) for k, v in sorted(by_channel.items())}
    if costs is not None:
        out["cost_per_1k_usd"] = 1000 * sum(costs) / n
    if latencies_ms:
        out["latency_ms_p50"] = _pct(latencies_ms, 50)
        out["latency_ms_p95"] = _pct(latencies_ms, 95)
    return out
