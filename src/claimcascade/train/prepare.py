"""Turn the processed dataset into chat-format files for LoRA fine-tuning.

Output layout matches what `mlx_lm.lora` (and most SFT trainers) expect:
    <out>/train.jsonl, <out>/valid.jsonl, <out>/test.jsonl
with one {"messages": [system, user, assistant]} object per line. The assistant turn is the
canonical JSON of the label, so the model learns exactly the output the router parses.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from claimcascade.data.io import read_jsonl, write_jsonl_atomic
from claimcascade.extract.base import EXTRACTION_SYSTEM_PROMPT, target_json
from claimcascade.schema import ClaimExtraction

SPLIT_NAMES = {"train": "train", "val": "valid", "test": "test"}


def to_chat(row: dict[str, Any]) -> dict[str, Any]:
    label = ClaimExtraction.model_validate(row["label"])
    return {
        "messages": [
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": row["text"]},
            {"role": "assistant", "content": target_json(label)},
        ]
    }


def prepare(processed_dir: Path, out_dir: Path, limit_train: int | None = None) -> dict[str, int]:
    counts = {}
    for src, dst in SPLIT_NAMES.items():
        rows = list(read_jsonl(processed_dir / f"{src}.jsonl"))
        if src == "train" and limit_train:
            rows = rows[:limit_train]
        counts[dst] = write_jsonl_atomic(out_dir / f"{dst}.jsonl", (to_chat(r) for r in rows))
    return counts
