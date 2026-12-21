"""Command-line entry point: `claimcascade data ...`."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer

from claimcascade.config import get_settings
from claimcascade.data.build import build_dataset, load_scenarios
from claimcascade.data.generate import (
    FatalAPIError,
    Paths,
    collect_batches,
    generate_online,
    submit_batches,
    usage_report,
)
from claimcascade.data.io import ids_in, write_jsonl_atomic
from claimcascade.data.prompts import render_user_prompt
from claimcascade.data.scenarios import sample_scenarios
from claimcascade.log import configure_logging

app = typer.Typer(no_args_is_help=True, help="claimcascade: cost-aware claims intake.")
data_app = typer.Typer(no_args_is_help=True, help="Synthetic dataset pipeline.")
app.add_typer(data_app, name="data")

DataDir = Annotated[
    Path | None, typer.Option(help="Data directory (default: CLAIMCASCADE_DATA_DIR or ./data).")
]


def _paths(data_dir: Path | None) -> Paths:
    s = get_settings()
    configure_logging(s.log_level, s.log_json)
    return Paths(data_dir or s.data_dir)


@data_app.command()
def sample(
    count: Annotated[int, typer.Option(min=1)] = 1000,
    seed: int = 42,
    data_dir: DataDir = None,
) -> None:
    """Sample scenarios (ground-truth labels). Deterministic for a given seed."""
    paths = _paths(data_dir)
    n = write_jsonl_atomic(
        paths.scenarios, (s.model_dump(mode="json") for s in sample_scenarios(seed, count))
    )
    typer.echo(f"wrote {n} scenarios to {paths.scenarios}")


@data_app.command()
def preview(index: int = 0, data_dir: DataDir = None) -> None:
    """Print the teacher prompt for one scenario (no API call)."""
    paths = _paths(data_dir)
    scenarios = list(load_scenarios(paths).values())
    typer.echo(render_user_prompt(scenarios[index]))


@data_app.command()
def generate(
    mode: Annotated[str, typer.Option(help="online | batch")] = "batch",
    limit: Annotated[int | None, typer.Option(help="Only the first N scenarios.")] = None,
    data_dir: DataDir = None,
) -> None:
    """Generate messages for scenarios that do not have one yet (resumable)."""
    paths, settings = _paths(data_dir), get_settings()
    scenarios = list(load_scenarios(paths).values())[:limit]
    try:
        if mode == "online":
            res = asyncio.run(generate_online(scenarios, paths, settings))
            typer.echo(json.dumps(res))
        elif mode == "batch":
            ids = submit_batches(scenarios, paths, settings)
            typer.echo(f"submitted {len(ids)} batch(es); run `claimcascade data collect --wait`")
        else:
            raise typer.BadParameter("mode must be online or batch")
    except FatalAPIError as e:
        typer.echo(f"fatal: {e}", err=True)
        raise typer.Exit(2) from e


@data_app.command()
def collect(wait: bool = False, data_dir: DataDir = None) -> None:
    """Download finished batch results."""
    paths = _paths(data_dir)
    typer.echo(json.dumps(collect_batches(paths, get_settings(), wait=wait)))


@data_app.command()
def build(data_dir: DataDir = None) -> None:
    """Validate, deduplicate and split into data/processed/{train,val,test}.jsonl."""
    paths = _paths(data_dir)
    typer.echo(json.dumps(build_dataset(paths), indent=2))


@data_app.command()
def status(data_dir: DataDir = None) -> None:
    """Progress and spend so far."""
    paths = _paths(data_dir)
    out = {
        "scenarios": len(ids_in(paths.scenarios)),
        "drafts": len(ids_in(paths.drafts)),
        "failures_logged": len(ids_in(paths.failures)),
        "usage": usage_report(paths, get_settings()),
    }
    typer.echo(json.dumps(out, indent=2))


if __name__ == "__main__":
    app()
