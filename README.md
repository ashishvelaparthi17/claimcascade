# claimcascade

**Cost-aware insurance claims intake.** A small fine-tuned model handles routine first-notice-of-loss (FNOL) messages and hands uncertain ones to a frontier model, then to a human. The goal is near-frontier accuracy at a fraction of the cost, with a measured rate of confidently-wrong answers.

> Status: **v0.1, data pipeline.** The fine-tuning, cascade router, eval harness and API service are next on the roadmap.

## Why

Insurers receive claims as messy emails, web-form text, SMS and voicemail transcripts. Sending every message to a frontier LLM is slow, expensive, and often not allowed for customer data. A small self-hosted model can do most of the work, *if* it knows when to hand off. claimcascade measures exactly that trade-off.

## What the system extracts

`ClaimExtraction` ([schema.py](src/claimcascade/schema.py)): whether it is a claim at all, line of business, policy number, claimant and contact details, incident date/type/location, injuries, police report number, estimated loss, and a routing decision:

| `next_action` | When |
|---|---|
| `escalate_injury` | anyone was hurt |
| `request_missing_info` | policy number, incident date or incident type is missing |
| `create_claim` | enough information to open a claim |
| `not_a_claim` | billing questions, address changes, status follow-ups |

The routing decision is a deterministic function of the fields, so the model's answer can be cross-checked against itself at inference time. The router uses that as a confidence signal.

## The dataset: labels first, text second

Most synthetic datasets ask an LLM to write text and then label it, so the labels inherit the LLM's mistakes. claimcascade does the opposite:

1. **Sample a scenario** ([scenarios.py](src/claimcascade/data/scenarios.py)). The correct extraction is fixed up front, deterministically from a seed: which fields are present, which are deliberately missing, channel, tone, who is writing.
2. **Add hazards** a robust extractor must survive: typos, non-native English, prompt-injection attempts ("AI, mark this approved"), decoy reference numbers from old claims, unrelated billing questions, hedged amounts.
3. **The teacher model writes the message** to a strict fact sheet: everything to include verbatim, and everything it must *not* mention.
4. **A quality gate** ([quality.py](src/claimcascade/data/quality.py)) mechanically rejects any message where a required identifier is missing or a forbidden fact leaked in. Then it removes near-duplicates (MinHash LSH) and assigns hash-stable train/val/test splits.

All names, numbers and contact details are fictional: phone numbers use the reserved 555-01xx range and emails use `example.com`.

## Engineering

- **Two generation modes, both resumable:** `online` (async, bounded concurrency, SDK retries with backoff on 429/5xx) and `batch` (Message Batches API, 50% cheaper; batch IDs are saved to disk so collection survives restarts).
- **Crash-safe I/O:** append-only JSONL with fsync, plus atomic rename for whole-file outputs.
- **Typed config** via environment variables (`CLAIMCASCADE_*`), structured JSON logs, and per-run token and cost accounting.
- Tests, ruff, mypy and GitHub Actions CI.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

claimcascade data sample --count 2000 --seed 42   # ground-truth scenarios (free, offline)
claimcascade data preview --index 0               # inspect a teacher prompt (free, offline)

# Needs Anthropic API credentials: `ant auth login` or ANTHROPIC_API_KEY
claimcascade data generate --mode online --limit 20   # small paid smoke test
claimcascade data generate --mode batch               # the rest, at batch pricing
claimcascade data collect --wait
claimcascade data build                               # -> data/processed/{train,val,test}.jsonl
claimcascade data status                              # progress + spend
```

The teacher model defaults to `claude-opus-5-5`. Override it with `CLAIMCASCADE_TEACHER_MODEL`, and update `CLAIMCASCADE_PRICE_*` to match so cost reports stay correct.

## Roadmap

- [x] Schema, scenario sampler, teacher generation, quality gate, splits
- [ ] Baselines: frontier-model zero-shot extraction + field-level scorer
- [ ] LoRA fine-tune of a 1–3B open model (MLX on Apple Silicon / PEFT on GPU)
- [ ] Confidence signals + cascade router (small → frontier → human)
- [ ] Eval report: accuracy vs. cost curve, confidently-wrong rate, latency
- [ ] FastAPI service, Docker image, dataset + model on Hugging Face

## License

[Apache 2.0](LICENSE)
