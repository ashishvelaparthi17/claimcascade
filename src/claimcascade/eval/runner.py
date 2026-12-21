"""Run an extractor over a dataset split, resumably, and score it."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from claimcascade.data.io import JsonlAppender, ids_in, read_jsonl
from claimcascade.eval.scorer import aggregate, score_item
from claimcascade.extract.base import Extractor, Prediction
from claimcascade.log import get_logger
from claimcascade.schema import ClaimExtraction

log = get_logger(__name__)


async def run_predictions(
    extractor: Extractor,
    rows: list[dict[str, Any]],
    out_path: Path,
    concurrency: int = 8,
) -> int:
    """Predict every row not already in `out_path`. Returns the number of new predictions."""
    done = ids_in(out_path, key="id")
    todo = [r for r in rows if r["id"] not in done]
    log.info("predict.start", extractor=extractor.name, pending=len(todo), done=len(done))
    sem = asyncio.Semaphore(concurrency)

    async def one(row: dict[str, Any]) -> tuple[str, Prediction]:
        async with sem:
            return row["id"], await extractor.extract(row["text"])

    tasks = [asyncio.create_task(one(r)) for r in todo]
    n = 0
    try:
        with JsonlAppender(out_path) as out:
            for fut in asyncio.as_completed(tasks):
                rid, pred = await fut
                out.write({"id": rid, **pred.to_record()})
                n += 1
                if n % 100 == 0:
                    log.info("predict.progress", done=n, remaining=len(todo) - n)
    except BaseException:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    return n


def load_predictions(path: Path) -> dict[str, Prediction]:
    return {r["id"]: Prediction.from_record(r) for r in read_jsonl(path)}


def score_predictions(rows: list[dict[str, Any]], preds: dict[str, Prediction]) -> dict[str, Any]:
    items, costs, lats = [], [], []
    for r in rows:
        p = preds.get(r["id"])
        truth = ClaimExtraction.model_validate(r["label"])
        items.append((score_item(truth, p.extraction if p else None), r["meta"]))
        if p is not None:
            costs.append(p.cost_usd)
            lats.append(p.latency_ms)
    return aggregate(items, costs=costs, latencies_ms=lats)
