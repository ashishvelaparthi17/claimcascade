"""Evaluation report: tiers alone vs. the calibrated cascade, as Markdown + PNG charts.

Protocol (no test-set peeking): thresholds are chosen on the validation split under a
risk budget, then reported once on the test split.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from claimcascade.cascade.simulate import CascadeResult, calibrate, pareto_front, simulate, sweep
from claimcascade.data.io import write_json_atomic
from claimcascade.eval.runner import score_predictions
from claimcascade.extract.base import Prediction

# Chart styling: validated default categorical slots on a white surface, recessive chrome.
SERIES = ["#257de0", "#f47230", "#00b894"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _style_axes(ax: Any) -> None:
    ax.set_facecolor("#ffffff")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _single_tier_point(scores: dict[str, Any]) -> tuple[float, float]:
    """A tier used alone automates everything: every wrong or critical answer is an error."""
    err = max(1 - scores["action_accuracy"], scores["critical_error_rate"])
    return scores.get("cost_per_1k_usd", 0.0), err


def plot_cost_vs_risk(
    test_sweep: list[CascadeResult],
    chosen: CascadeResult,
    tier_points: dict[str, tuple[float, float]],
    path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    front = pareto_front(test_sweep)
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=160)
    _style_axes(ax)
    ax.plot(
        [r.cost_per_1k_usd for r in front],
        [100 * r.auto_error_rate for r in front],
        color=SERIES[0],
        linewidth=2,
        marker="o",
        markersize=4,
        label="Cascade policies",
    )
    for i, (name, (x, y)) in enumerate(tier_points.items(), start=1):
        color = SERIES[i % len(SERIES)]
        ax.scatter(
            [x],
            [100 * y],
            s=64,
            color=color,
            edgecolors="#ffffff",
            linewidths=2,
            zorder=3,
            label=f"{name} alone",
        )
        ax.annotate(
            f"{name} alone",
            (x, 100 * y),
            xytext=(6, 6),
            textcoords="offset points",
            color=INK,
            fontsize=9,
        )
    ax.scatter(
        [chosen.cost_per_1k_usd],
        [100 * chosen.auto_error_rate],
        s=150,
        marker="*",
        color=SERIES[0],
        edgecolors="#ffffff",
        linewidths=1.5,
        zorder=4,
    )
    ax.annotate(
        "chosen policy",
        (chosen.cost_per_1k_usd, 100 * chosen.auto_error_rate),
        xytext=(8, -14),
        textcoords="offset points",
        color=INK,
        fontsize=9,
        fontweight="bold",
    )
    ax.set_xlabel("Cost per 1,000 messages (USD, models + human review)", color=INK_2)
    ax.set_ylabel("Confidently wrong (% of messages)", color=INK_2)
    ax.set_title("Cost vs. risk on the test split", color=INK, loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(path, facecolor="#ffffff")
    plt.close(fig)


def plot_hazards(by_system: dict[str, dict[str, float]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hazards = sorted({h for d in by_system.values() for h in d})
    systems = list(by_system)
    height = 0.8 / max(len(systems), 1)
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(hazards) + 1.4), dpi=160)
    _style_axes(ax)
    ax.grid(True, axis="x", color=GRID)
    ax.grid(False, axis="y")
    for i, name in enumerate(systems):
        ys = [j + i * height for j in range(len(hazards))]
        vals = [100 * by_system[name].get(h, 0.0) for h in hazards]
        ax.barh(
            ys,
            vals,
            height=height * 0.9,
            color=SERIES[i % len(SERIES)],
            label=name,
            edgecolor="#ffffff",
            linewidth=1,
        )
    ax.set_yticks([j + height * (len(systems) - 1) / 2 for j in range(len(hazards))])
    ax.set_yticklabels([h.replace("_", " ") for h in hazards], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Routing-decision accuracy (%)", color=INK_2)
    ax.set_title("Robustness by hazard", color=INK, loc="left", fontsize=12, pad=28)
    ax.legend(
        frameon=False,
        fontsize=9,
        labelcolor=INK_2,
        ncol=len(systems),
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
    )
    fig.tight_layout()
    fig.savefig(path, facecolor="#ffffff")
    plt.close(fig)


def _row(name: str, s: dict[str, Any]) -> str:
    return (
        f"| {name} | {100 * s['action_accuracy']:.1f}% | {100 * s['exact_match']:.1f}% | "
        f"{100 * s['critical_error_rate']:.2f}% | {s.get('cost_per_1k_usd', 0):.3f} | "
        f"{s.get('latency_ms_p50', 0):.0f} / {s.get('latency_ms_p95', 0):.0f} |"
    )


def build_report(
    val_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    preds: dict[str, dict[str, dict[str, Prediction]]],  # tier -> split -> id -> Prediction
    out_dir: Path,
    human_cost_usd: float,
    max_auto_error_rate: float = 0.01,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tier_scores = {t: score_predictions(test_rows, p["test"]) for t, p in preds.items()}

    chosen_val = calibrate(
        sweep(val_rows, preds["small"]["val"], preds["large"]["val"], human_cost_usd),
        max_auto_error_rate,
    )
    chosen = simulate(
        test_rows, preds["small"]["test"], preds["large"]["test"], chosen_val.policy, human_cost_usd
    )
    test_sweep = sweep(test_rows, preds["small"]["test"], preds["large"]["test"], human_cost_usd)

    plot_cost_vs_risk(
        test_sweep,
        chosen,
        {t: _single_tier_point(s) for t, s in tier_scores.items()},
        out_dir / "cost_vs_risk.png",
    )
    plot_hazards(
        {t: s["action_accuracy_by_hazard"] for t, s in tier_scores.items()}, out_dir / "hazards.png"
    )

    summary = {
        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
        "risk_budget": max_auto_error_rate,
        "tiers": tier_scores,
        "cascade": chosen.to_dict(),
        "cascade_policy_chosen_on": "val",
    }
    write_json_atomic(out_dir / "summary.json", summary)

    lines = [
        "# claimcascade evaluation report",
        "",
        f"Test messages: **{len(test_rows)}** · risk budget: **≤{100 * max_auto_error_rate:.1f}%** "
        "confidently-wrong decisions · policy calibrated on the validation split.",
        "",
        "## Each model alone",
        "",
        "| System | Routing accuracy | Exact match | Critical errors | Cost / 1k (USD) | "
        "Latency p50 / p95 (ms) |",
        "|---|---|---|---|---|---|",
        *(_row(t, s) for t, s in tier_scores.items()),
        "",
        "## The cascade (small → large → human)",
        "",
        "| Handled by small | by large | by human | Auto accuracy | Confidently wrong | "
        "Critical auto errors | Cost / 1k (USD) |",
        "|---|---|---|---|---|---|---|",
        f"| {100 * chosen.share['small']:.1f}% | {100 * chosen.share['large']:.1f}% | "
        f"{100 * chosen.share['human']:.1f}% | {100 * chosen.auto_action_accuracy:.1f}% | "
        f"{100 * chosen.auto_error_rate:.2f}% | {chosen.critical_auto_errors} | "
        f"{chosen.cost_per_1k_usd:.2f} |",
        "",
        f"Chosen policy: `{json.dumps(chosen.policy.to_dict())}`. Cost includes "
        f"${human_cost_usd:.2f} per human review.",
        "",
        "![Cost vs risk](cost_vs_risk.png)",
        "",
        "![Robustness by hazard](hazards.png)",
        "",
        "Critical errors = missed injury escalations, claims opened with missing information, "
        "and invented identifiers. Self-hosted model cost is an estimate at cloud-GPU prices "
        "(configurable).",
    ]
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
