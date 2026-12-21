"""The claims-intake contract.

`ClaimExtraction` is what every model in the cascade (small fine-tuned model, frontier
model, human) must produce from a raw first-notice-of-loss (FNOL) message. A field is
`None` when the message does not state it; models must not guess.

`next_action` is not free-form: it is fully determined from the extracted fields by
`derive_next_action`, so a correct extraction always implies a correct routing decision
and the two can be cross-checked at inference time.
"""

from __future__ import annotations

import datetime as dt
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class LineOfBusiness(StrEnum):
    AUTO = "auto"
    HOME = "home"
    RENTERS = "renters"


class IncidentType(StrEnum):
    COLLISION = "collision"
    THEFT = "theft"
    VANDALISM = "vandalism"
    GLASS = "glass"
    WEATHER = "weather"  # hail, wind, storm
    WATER_DAMAGE = "water_damage"
    FIRE = "fire"
    OTHER = "other"


INCIDENT_TYPES_BY_LOB: dict[LineOfBusiness, tuple[IncidentType, ...]] = {
    LineOfBusiness.AUTO: (
        IncidentType.COLLISION,
        IncidentType.THEFT,
        IncidentType.VANDALISM,
        IncidentType.GLASS,
        IncidentType.WEATHER,
    ),
    LineOfBusiness.HOME: (
        IncidentType.WATER_DAMAGE,
        IncidentType.FIRE,
        IncidentType.WEATHER,
        IncidentType.THEFT,
        IncidentType.VANDALISM,
    ),
    LineOfBusiness.RENTERS: (
        IncidentType.THEFT,
        IncidentType.WATER_DAMAGE,
        IncidentType.FIRE,
        IncidentType.VANDALISM,
    ),
}


class NextAction(StrEnum):
    CREATE_CLAIM = "create_claim"  # enough information to open a claim
    REQUEST_MISSING_INFO = "request_missing_info"  # required fields missing
    ESCALATE_INJURY = "escalate_injury"  # bodily injury: route to injury desk now
    NOT_A_CLAIM = "not_a_claim"  # billing question, spam, etc.


# Fields without which a claim cannot be opened.
REQUIRED_FOR_CLAIM: tuple[str, ...] = ("policy_number", "incident_date", "incident_type")


class ClaimExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    is_claim: bool = Field(description="False for messages that are not reporting a loss.")
    line_of_business: LineOfBusiness | None = None
    policy_number: str | None = Field(default=None, description="Exactly as written.")
    claimant_name: str | None = None
    contact_phone: str | None = None
    contact_email: str | None = None
    incident_date: dt.date | None = None
    incident_type: IncidentType | None = None
    incident_city: str | None = None
    incident_state: str | None = Field(default=None, description="Two-letter US state code.")
    injuries_reported: bool | None = None
    police_report_number: str | None = None
    estimated_loss_usd: int | None = Field(default=None, ge=0)
    next_action: NextAction


def derive_next_action(
    *,
    is_claim: bool,
    injuries_reported: bool | None,
    policy_number: str | None,
    incident_date: dt.date | None,
    incident_type: IncidentType | None,
) -> NextAction:
    """Deterministic routing policy. Injury beats everything; then completeness."""
    if not is_claim:
        return NextAction.NOT_A_CLAIM
    if injuries_reported:
        return NextAction.ESCALATE_INJURY
    if policy_number is None or incident_date is None or incident_type is None:
        return NextAction.REQUEST_MISSING_INFO
    return NextAction.CREATE_CLAIM


def is_consistent(extraction: ClaimExtraction) -> bool:
    """True when the predicted next_action agrees with the predicted fields.

    Used as a cheap self-consistency signal by the cascade router.
    """
    return extraction.next_action == derive_next_action(
        is_claim=extraction.is_claim,
        injuries_reported=extraction.injuries_reported,
        policy_number=extraction.policy_number,
        incident_date=extraction.incident_date,
        incident_type=extraction.incident_type,
    )
