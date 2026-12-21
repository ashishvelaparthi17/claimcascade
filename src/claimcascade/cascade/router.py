"""The cascade: small model -> large model -> human.

Stage 1 (small) is accepted only when its output is valid JSON, self-consistent (the routing
decision matches its own fields) and its minimum token log-probability clears a threshold.
Otherwise the message goes to stage 2 (large). Stage 2 is accepted when its output is valid
and self-consistent, unless the two models disagree on the routing decision and
`human_on_disagreement` is set. Everything else goes to a human.

The same policy runs live (service) and offline (replaying stored predictions), so
thresholds can be tuned on validation data without calling any model again.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from claimcascade.extract.base import Prediction
from claimcascade.schema import ClaimExtraction


class Stage(StrEnum):
    SMALL = "small"
    LARGE = "large"
    HUMAN = "human"


@dataclass(frozen=True)
class Policy:
    small_min_logprob: float = -1.0  # accept small only if min token logprob >= this
    human_on_disagreement: bool = True  # small & large disagree on next_action -> human

    def to_dict(self) -> dict[str, float | bool]:
        return {
            "small_min_logprob": self.small_min_logprob,
            "human_on_disagreement": self.human_on_disagreement,
        }


@dataclass(frozen=True)
class Decision:
    stage: Stage
    extraction: ClaimExtraction | None  # None when routed to a human
    reason: str
    cost_usd: float  # model cost incurred (human cost added separately)
    latency_ms: float


def small_accepts(p: Prediction, policy: Policy) -> tuple[bool, str]:
    if not p.valid:
        return False, f"small_invalid:{p.error}"
    if not p.consistent:
        return False, "small_inconsistent"
    if p.min_logprob is None:
        return False, "small_no_confidence"
    if p.min_logprob < policy.small_min_logprob:
        return False, "small_low_confidence"
    return True, "small_confident"


def decide(small: Prediction, large: Prediction | None, policy: Policy) -> Decision:
    """Route one message given the small prediction and (if needed) the large one."""
    ok, reason = small_accepts(small, policy)
    if ok:
        return Decision(Stage.SMALL, small.extraction, reason, small.cost_usd, small.latency_ms)

    cost, latency = small.cost_usd, small.latency_ms
    if large is None:
        return Decision(Stage.HUMAN, None, f"{reason}|no_large", cost, latency)
    cost += large.cost_usd
    latency += large.latency_ms
    if not large.valid or not large.consistent:
        return Decision(Stage.HUMAN, None, f"{reason}|large_unusable", cost, latency)
    if (
        policy.human_on_disagreement
        and small.extraction is not None
        and large.extraction is not None
        and small.extraction.next_action != large.extraction.next_action
    ):
        return Decision(Stage.HUMAN, None, f"{reason}|disagreement", cost, latency)
    return Decision(Stage.LARGE, large.extraction, f"{reason}|large_accepted", cost, latency)
