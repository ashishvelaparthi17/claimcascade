"""Command-line entry point.

claimcascade data     sample | preview | generate | collect | build | status
claimcascade train    prepare
claimcascade eval     predict | score
claimcascade cascade  calibrate
claimcascade report
claimcascade serve
claimcascade release  dataset | model
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated, Any

import typer

from claimcascade.config import Settings, get_settings
from claimcascade.data.build import build_dataset, load_scenarios
from claimcascade.data.generate import (
    FatalAPIError,
    Paths,
    collect_batches,
    generate_local,
    generate_online,
    submit_batches,
    usage_report,
)
from claimcascade.data.io import ids_in, read_jsonl, write_json_atomic, write_jsonl_atomic
from claimcascade.data.prompts import render_user_prompt
from claimcascade.data.scenarios import sample_scenarios
from claimcascade.log import configure_logging

app = typer.Typer(no_args_is_help=True, help="claimcascade: cost-aware claims intake.")
data_app = typer.Typer(no_args_is_help=True, help="Synthetic dataset pipeline.")
train_app = typer.Typer(no_args_is_help=True, help="Fine-tuning data preparation.")
eval_app = typer.Typer(no_args_is_help=True, help="Run and score models.")
cascade_app = typer.Typer(no_args_is_help=True, help="Cascade calibration.")
release_app = typer.Typer(no_args_is_help=True, help="Publish to the Hugging Face Hub.")
for sub, name in (
    (data_app, "data"),
    (train_app, "train"),
    (eval_app, "eval"),
    (cascade_app, "cascade"),
    (release_app, "release"),
):
    app.add_typer(sub, name=name)

DataDir = Annotated[
    Path | None, typer.Option(help="Data directory (default: CLAIMCASCADE_DATA_DIR or ./data).")
]
Split = Annotated[str, typer.Option(help="val | test")]


def _setup(data_dir: Path | None = None) -> tuple[Settings, Paths]:
    s = get_settings()
    configure_logging(s.log_level, s.log_json)
    return s, Paths(data_dir or s.data_dir)


def _rows(paths: Paths, split: str) -> list[dict[str, Any]]:
    f = paths.root / "processed" / f"{split}.jsonl"
    if not f.exists():
        raise typer.BadParameter(f"{f} not found; run `claimcascade data build` first")
    return list(read_jsonl(f))


def _pred_path(settings: Settings, tier: str, split: str) -> Path:
    return settings.runs_dir / "preds" / f"{tier}_{split}.jsonl"


# ------------------------------------------------------------------------------- data


@data_app.command()
def sample(
    count: Annotated[int, typer.Option(min=1)] = 1000, seed: int = 42, data_dir: DataDir = None
) -> None:
    """Sample scenarios (ground-truth labels). Deterministic for a given seed."""
    _, paths = _setup(data_dir)
    n = write_jsonl_atomic(
        paths.scenarios, (s.model_dump(mode="json") for s in sample_scenarios(seed, count))
    )
    typer.echo(f"wrote {n} scenarios to {paths.scenarios}")


@data_app.command()
def preview(index: int = 0, data_dir: DataDir = None) -> None:
    """Print the teacher prompt for one scenario (no model call)."""
    _, paths = _setup(data_dir)
    typer.echo(render_user_prompt(list(load_scenarios(paths).values())[index]))


@data_app.command()
def generate(
    mode: Annotated[
        str, typer.Option(help="local (free) | online | batch (Claude, paid)")
    ] = "local",
    limit: Annotated[int | None, typer.Option(help="Only the first N scenarios.")] = None,
    data_dir: DataDir = None,
) -> None:
    """Write messages for scenarios that do not have one yet (resumable)."""
    settings, paths = _setup(data_dir)
    scenarios = list(load_scenarios(paths).values())[:limit]
    try:
        if mode == "local":
            typer.echo(json.dumps(asyncio.run(generate_local(scenarios, paths, settings))))
        elif mode == "online":
            typer.echo(json.dumps(asyncio.run(generate_online(scenarios, paths, settings))))
        elif mode == "batch":
            ids = submit_batches(scenarios, paths, settings)
            typer.echo(f"submitted {len(ids)} batch(es); run `claimcascade data collect --wait`")
        else:
            raise typer.BadParameter("mode must be local, online or batch")
    except FatalAPIError as e:
        typer.echo(f"fatal: {e}", err=True)
        raise typer.Exit(2) from e


@data_app.command()
def collect(wait: bool = False, data_dir: DataDir = None) -> None:
    """Download finished Claude batch results."""
    settings, paths = _setup(data_dir)
    typer.echo(json.dumps(collect_batches(paths, settings, wait=wait)))


@data_app.command()
def build(data_dir: DataDir = None) -> None:
    """Validate, deduplicate and split into data/processed/{train,val,test}.jsonl."""
    _, paths = _setup(data_dir)
    typer.echo(json.dumps(build_dataset(paths), indent=2))


@data_app.command()
def status(data_dir: DataDir = None) -> None:
    """Progress and (estimated) spend so far."""
    settings, paths = _setup(data_dir)
    typer.echo(
        json.dumps(
            {
                "scenarios": len(ids_in(paths.scenarios)),
                "drafts": len(ids_in(paths.drafts)),
                "failures_logged": len(ids_in(paths.failures)),
                "usage": usage_report(paths, settings),
            },
            indent=2,
        )
    )


# ------------------------------------------------------------------------------- train


@train_app.command("prepare")
def train_prepare(
    out: Path = Path("data/sft"), limit_train: int | None = None, data_dir: DataDir = None
) -> None:
    """Write chat-format train/valid/test files for LoRA fine-tuning."""
    from claimcascade.train.prepare import prepare

    _, paths = _setup(data_dir)
    typer.echo(json.dumps(prepare(paths.root / "processed", out, limit_train)))


# ------------------------------------------------------------------------------- eval


@eval_app.command("predict")
def eval_predict(
    tier: Annotated[str, typer.Option(help="small | large | claude")],
    split: Split = "test",
    limit: int | None = None,
    data_dir: DataDir = None,
) -> None:
    """Run one model tier over a split (resumable)."""
    from claimcascade.eval.runner import run_predictions
    from claimcascade.extract.factory import build_extractor

    settings, paths = _setup(data_dir)
    rows = _rows(paths, split)[:limit]
    concurrency = settings.concurrency if tier == "claude" else settings.local_concurrency

    async def go() -> int:
        ex = build_extractor(tier, settings)
        try:
            return await run_predictions(ex, rows, _pred_path(settings, tier, split), concurrency)
        finally:
            await ex.aclose()

    typer.echo(f"{asyncio.run(go())} new predictions -> {_pred_path(settings, tier, split)}")


@eval_app.command("score")
def eval_score(
    tier: Annotated[str, typer.Option()], split: Split = "test", data_dir: DataDir = None
) -> None:
    """Score stored predictions for one tier."""
    from claimcascade.eval.runner import load_predictions, score_predictions

    settings, paths = _setup(data_dir)
    preds = load_predictions(_pred_path(settings, tier, split))
    typer.echo(json.dumps(score_predictions(_rows(paths, split), preds), indent=2))


# ------------------------------------------------------------------------------- cascade


@cascade_app.command("calibrate")
def cascade_calibrate(
    budget: Annotated[float, typer.Option(help="Max share of confidently-wrong decisions.")] = 0.01,
    data_dir: DataDir = None,
) -> None:
    """Pick the cheapest routing policy within the risk budget on the validation split."""
    from claimcascade.cascade.simulate import calibrate, sweep
    from claimcascade.eval.runner import load_predictions

    settings, paths = _setup(data_dir)
    rows = _rows(paths, "val")
    small = load_predictions(_pred_path(settings, "small", "val"))
    large = load_predictions(_pred_path(settings, "large", "val"))
    results = sweep(rows, small, large, settings.human_review_cost_usd)
    best = calibrate(results, budget)
    out = settings.runs_dir / "latest"
    write_json_atomic(out / "policy.json", best.policy.to_dict())
    write_json_atomic(out / "calibration_sweep.json", [r.to_dict() for r in results])
    typer.echo(json.dumps(best.to_dict(), indent=2))
    typer.echo(f"policy -> {out / 'policy.json'}")


# ------------------------------------------------------------------------------- report


@app.command()
def report(
    budget: float = 0.01,
    include_claude: bool = False,
    out: Path = Path("runs/latest/report"),
    data_dir: DataDir = None,
) -> None:
    """Build REPORT.md + charts from stored val/test predictions."""
    from claimcascade.eval.report import build_report
    from claimcascade.eval.runner import load_predictions

    settings, paths = _setup(data_dir)
    tiers = ["small", "large"] + (["claude"] if include_claude else [])
    preds = {
        t: {sp: load_predictions(_pred_path(settings, t, sp)) for sp in ("val", "test")}
        for t in tiers
    }
    summary = build_report(
        _rows(paths, "val"),
        _rows(paths, "test"),
        preds,
        out,
        settings.human_review_cost_usd,
        budget,
    )
    typer.echo(json.dumps(summary["cascade"], indent=2))
    typer.echo(f"report -> {out / 'REPORT.md'}")


# ------------------------------------------------------------------------------- serve


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000, workers: int = 1) -> None:
    """Run the intake API (models must be served separately: scripts/serve_models.sh)."""
    import uvicorn

    uvicorn.run(
        "claimcascade.service.app:app_factory", factory=True, host=host, port=port, workers=workers
    )


# ------------------------------------------------------------------------------- release


@release_app.command("dataset")
def release_dataset(
    repo_id: str, github_user: str, private: bool = False, data_dir: DataDir = None
) -> None:
    """Upload data/processed to a Hugging Face dataset repo."""
    from claimcascade.release.hf import publish_dataset

    _, paths = _setup(data_dir)
    typer.echo(publish_dataset(paths.root / "processed", repo_id, github_user, private))


@release_app.command("model")
def release_model(
    model_dir: Path,
    repo_id: str,
    base_model: str,
    github_user: str,
    metrics_file: Path | None = None,
    private: bool = False,
) -> None:
    """Upload a fused model directory to a Hugging Face model repo."""
    from claimcascade.release.hf import publish_model

    metrics = json.loads(metrics_file.read_text()) if metrics_file else None
    typer.echo(publish_model(model_dir, repo_id, base_model, github_user, metrics, private))


if __name__ == "__main__":
    app()
