# claimcascade: design notes

## Problem

A personal-lines insurer receives first notice of loss (FNOL) as free text: emails, web forms, SMS and voicemail transcripts. Intake has to turn each message into structured fields and a routing decision. A frontier LLM does this well, but at production volume it is expensive and slow, and sending policyholder data to an external API may be prohibited. A small self-hosted model is cheap and private, but it makes more mistakes.

**Question this project answers:** how much of the traffic can a small fine-tuned model handle on its own, and how should the rest be routed, so that total cost is minimized while the rate of *confidently wrong* decisions stays under a set budget?

## Decisions

### 1. Routing is a function of the fields
`next_action` is derived deterministically from `is_claim`, `injuries_reported` and the three required fields (`schema.derive_next_action`). That gives us:
- a single source of truth for business policy, kept out of model weights;
- a free self-consistency check at inference: if a model's predicted action disagrees with its own predicted fields, that's a strong signal to escalate.

### 2. Labels first, text second
Synthetic datasets usually have a model write and label text, so label noise equals the model's error rate. Here a seeded sampler fixes the ground truth first, and the teacher only writes text to a fact sheet. Missing fields are *designed* (sampled at set rates), not accidental, so the dataset has a known number of `request_missing_info` cases.

Trade-off: realism depends on the teacher following the fact sheet. That's what the quality gate is for.

### 3. Mechanical quality gate over LLM-as-judge
Every identifier is generated in a recognizable format (`AUT-########`, `PR-YYYY-#####`, 555-01xx phones, `example.com` emails). So "required fact present" and "forbidden fact leaked" are regex and substring checks: deterministic, free and auditable. Rejections carry reason codes, so the rejection profile is part of the build report. Things that can't be checked mechanically (injury wording, relative dates) are covered by spot audits and by the downstream eval.

### 4. Hazards are explicit and tagged
Typos, non-native phrasing, prompt injection, decoy reference numbers, unrelated questions and hedged amounts are sampled per scenario and stored in `meta.hazards`. The eval can then report accuracy per hazard; for example, "prompt injection changes the routing decision in X% of cases."

### 5. Splits by hash, not by shuffle
`assign_split` hashes the scenario ID, so generating more data never moves an existing example between train and test. Dedup happens before splitting, so near-duplicates can't leak across splits.

### 6. Generation is resumable and cheap by default
- Batch API is the default (50% price). Batch IDs are saved to disk after each submit, so a crash between submit and collect loses nothing.
- Online mode caps concurrency with a semaphore and relies on the SDK's retries (exponential backoff, `retry-after`). Auth or unknown-model errors stop the run immediately, since every request would fail.
- Output is append-only JSONL with periodic fsync. A truncated last line from a crash is skipped on read, and finished scenario IDs are never requested again.

## Known limitations (v0.1)

- One loss per message; multi-claim messages are on the roadmap.
- English only; US personal lines only.
- Relative dates ("last Tuesday") are generated only when the incident is at most 6 days before the received date, to keep labels unambiguous.
- The teacher's style can leak into the data. Mitigations: tone, channel and writer variety, MinHash dedup, and later, a small human-written test set.
