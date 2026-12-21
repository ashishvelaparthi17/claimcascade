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

### 6. Generation is resumable and cheap
- Local open models are the default ($0). With Claude, the Batch API is preferred (50% price), and batch IDs are saved to disk after each submit, so a crash between submit and collect loses nothing.
- Online mode caps concurrency with a semaphore and relies on the SDK's retries (exponential backoff, `retry-after`). Auth or unknown-model errors stop the run immediately, since every request would fail.
- Output is append-only JSONL with periodic fsync. A truncated last line from a crash is skipped on read, and finished scenario IDs are never requested again.

### 7. Open models by default
The teacher, the large tier and the small tier are all open models served locally, so the whole project runs at $0 and no customer text ever leaves the machine. That matches how regulated insurers actually deploy. Claude is a drop-in option for the teacher or as a comparison tier. Trade-off: a 7B teacher writes plainer, less varied messages than a frontier model, so the quality gate and dedup matter more.

### 8. Confidence = self-consistency + token log-probabilities
The small model's answer is accepted only if it is valid JSON, its routing decision matches its own fields, and its *minimum* token log-probability clears a threshold. The minimum, not the mean, is used because one shaky digit in a policy number is what matters. The large tier has no threshold. It is accepted when valid and consistent, unless it disagrees with the small model on the routing decision; disagreement goes to a human.

### 9. Calibrate offline, against a risk budget
Both tiers are run once over validation and test. The router is then replayed offline across a grid of thresholds (`cascade/simulate.py`), so tuning costs no model calls. Calibration picks the *cheapest* policy whose confidently-wrong rate on validation stays within the budget (default 1%), and that one policy is reported on test. Human review is priced in (default $4 per message), so "send everything to a human" is never a free answer.

### 10. A service that fails safe
Every failure path in the API (model server down, invalid output, deadline exceeded, unexpected exception) ends in `stage: human`, never an automatic decision. The API holds no state and calls the model tiers over HTTP, so API replicas and each model tier scale independently. Load beyond `service_max_inflight` is shed with a 503 instead of queueing until everything times out.

## Known limitations (v0.1)

- One loss per message; multi-claim messages are on the roadmap.
- English only; US personal lines only.
- Relative dates ("last Tuesday") are generated only when the incident is at most 6 days before the received date, to keep labels unambiguous.
- The teacher's style can leak into the data. Mitigations: tone, channel and writer variety, MinHash dedup, and later, a small human-written test set.
- Token log-probabilities are a heuristic confidence signal, not a calibrated probability. The cascade only uses them as a ranking, with thresholds set empirically.
- Self-hosted cost figures are estimates at cloud-GPU prices (configurable); latency is measured.
