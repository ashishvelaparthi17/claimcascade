"""Publish the dataset and the fine-tuned model to the Hugging Face Hub.

Requires `pip install claimcascade[release]` and a Hub login (`hf auth login`).
Every upload is opt-in: nothing is published unless these functions are called.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DATASET_CARD = """\
---
license: cc-by-4.0
task_categories: [token-classification, text-generation]
language: [en]
tags: [insurance, claims, fnol, information-extraction, synthetic]
pretty_name: claimcascade FNOL intake
size_categories: [1K<n<10K]
---

# claimcascade FNOL intake dataset

Synthetic first-notice-of-loss messages (email, web form, SMS, voicemail transcript) for US
personal-lines insurance, each with a structured label and a routing decision.

**Labels are fixed before the text is written:** a seeded sampler decides the ground truth,
a language model writes a message to a strict fact sheet, and a mechanical quality gate
rejects any message whose text disagrees with its label. All people, numbers and contact
details are fictional (555-01xx phones, example.com emails).

Built with [claimcascade](https://github.com/{github}/claimcascade).

## Splits
{splits}

## Fields
`text`, `label` (ClaimExtraction: is_claim, line_of_business, policy_number, claimant_name,
contact_phone, contact_email, incident_date, incident_type, incident_city, incident_state,
injuries_reported, police_report_number, estimated_loss_usd, next_action), `meta` (channel,
tone, writer, hazards, non_claim_kind).

## Build report
```json
{report}
```
"""

MODEL_CARD = """\
---
license: apache-2.0
base_model: {base_model}
library_name: mlx
tags: [insurance, claims, information-extraction, lora, mlx]
---

# claimcascade small extractor

{base_model} fine-tuned with LoRA to turn insurance claim messages into structured JSON. It
is the first stage of the [claimcascade](https://github.com/{github}/claimcascade) cascade:
confident outputs are accepted, uncertain ones go to a larger model or a human.

## Evaluation (test split)
```json
{metrics}
```
"""


def publish_dataset(
    processed_dir: Path, repo_id: str, github_user: str, private: bool = False
) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    report = json.loads((processed_dir / "build_report.json").read_text(encoding="utf-8"))
    splits = "\n".join(f"- {k}: {v}" for k, v in report["split_sizes"].items())
    card = DATASET_CARD.format(
        github=github_user, splits=splits, report=json.dumps(report, indent=2)
    )
    (processed_dir / "README.md").write_text(card, encoding="utf-8")
    api.upload_folder(
        folder_path=str(processed_dir),
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=["*.jsonl", "README.md", "build_report.json"],
    )
    return f"https://huggingface.co/datasets/{repo_id}"


def publish_model(
    model_dir: Path,
    repo_id: str,
    base_model: str,
    github_user: str,
    metrics: dict[str, Any] | None = None,
    private: bool = False,
) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    card = MODEL_CARD.format(
        base_model=base_model, github=github_user, metrics=json.dumps(metrics or {}, indent=2)
    )
    (model_dir / "README.md").write_text(card, encoding="utf-8")
    api.upload_folder(folder_path=str(model_dir), repo_id=repo_id, repo_type="model")
    return f"https://huggingface.co/{repo_id}"
