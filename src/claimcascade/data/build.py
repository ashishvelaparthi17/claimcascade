"""Assemble the released dataset from scenarios + teacher drafts."""

from __future__ import annotations

from collections import Counter
from typing import Any

from claimcascade.data.generate import Paths
from claimcascade.data.io import read_jsonl, write_json_atomic, write_jsonl_atomic
from claimcascade.data.prompts import DraftMessage, render_message
from claimcascade.data.quality import (
    assign_split,
    check_message,
    near_duplicates,
    rejection_summary,
)
from claimcascade.data.scenarios import Scenario
from claimcascade.log import get_logger

log = get_logger(__name__)


def load_scenarios(paths: Paths) -> dict[str, Scenario]:
    return {r["scenario_id"]: Scenario.model_validate(r) for r in read_jsonl(paths.scenarios)}


def build_dataset(paths: Paths, dedup_threshold: float = 0.8) -> dict[str, Any]:
    scenarios = load_scenarios(paths)
    texts: dict[str, str] = {}
    reasons: dict[str, list[str]] = {}

    for d in read_jsonl(paths.drafts):
        sid = d["scenario_id"]
        s = scenarios.get(sid)
        if s is None or sid in texts or sid in reasons:
            continue
        text = render_message(s, DraftMessage(subject=d["subject"], body=d["body"]))
        problems = check_message(s, text)
        if problems:
            reasons[sid] = problems
        else:
            texts[sid] = text

    dupes = near_duplicates(texts, threshold=dedup_threshold)
    for sid in dupes:
        reasons[sid] = ["near_duplicate"]
        del texts[sid]

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for sid, text in texts.items():
        s = scenarios[sid]
        splits[assign_split(sid)].append(
            {
                "id": sid,
                "text": text,
                "label": s.truth.model_dump(mode="json"),
                "meta": {
                    "channel": s.channel.value,
                    "tone": s.tone.value,
                    "writer": s.writer.value,
                    "hazards": [h.value for h in s.hazards],
                    "non_claim_kind": s.non_claim_kind.value if s.non_claim_kind else None,
                },
            }
        )

    out = paths.root / "processed"
    for name, rows in splits.items():
        rows.sort(key=lambda r: r["id"])
        write_jsonl_atomic(out / f"{name}.jsonl", rows)

    report = {
        "drafts_considered": len(texts) + len(reasons),
        "kept": len(texts),
        "rejected": len(reasons),
        "rejection_reasons": rejection_summary(reasons.values()),
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "next_action_distribution": dict(
            Counter(r["label"]["next_action"] for rows in splits.values() for r in rows)
        ),
    }
    write_json_atomic(out / "build_report.json", report)
    log.info("build.done", **{k: v for k, v in report.items() if k != "rejection_reasons"})
    return report
