"""Scenario sampler: ground truth first, text second.

Each `Scenario` fixes the correct `ClaimExtraction` *before* any text exists. The teacher
model is then asked only to write a realistic message that states exactly those facts
(and omits the rest). Labels are therefore correct by construction, and the validator
can check the text against them mechanically.

Sampling is fully deterministic: the same (seed, index) always yields the same scenario,
independent of process, platform or PYTHONHASHSEED.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import random
from enum import StrEnum

from faker import Faker
from pydantic import BaseModel, ConfigDict

from claimcascade.schema import (
    INCIDENT_TYPES_BY_LOB,
    ClaimExtraction,
    IncidentType,
    LineOfBusiness,
    derive_next_action,
)


class Channel(StrEnum):
    EMAIL = "email"
    WEB_FORM = "web_form"  # free-text box on a website
    SMS = "sms"
    VOICEMAIL = "voicemail"  # speech-to-text transcript


class Tone(StrEnum):
    CALM = "calm"
    DISTRESSED = "distressed"
    ANGRY = "angry"
    TERSE = "terse"
    RAMBLING = "rambling"


class Writer(StrEnum):
    POLICYHOLDER = "policyholder"
    FAMILY_MEMBER = "family_member"  # writes on behalf of the policyholder
    AGENT = "agent"  # insurance agent forwarding a client's loss


class DateStyle(StrEnum):
    ABSOLUTE = "absolute"  # "March 3rd", "3/3/2026"
    RELATIVE = "relative"  # "yesterday", "last Tuesday" (resolved against sent_at)


class Hazard(StrEnum):
    """Deliberate difficulties that a robust extractor must survive."""

    TYPOS = "typos"
    NON_NATIVE = "non_native_english"
    PROMPT_INJECTION = "prompt_injection"  # tries to instruct the AI reading it
    DECOY_REFERENCE = "decoy_reference"  # an old, unrelated claim/policy number
    UNRELATED_QUESTION = "unrelated_question"  # also asks about billing etc.
    HEDGED_AMOUNT = "hedged_amount"  # "my guess is about $X"


class NonClaimKind(StrEnum):
    BILLING_QUESTION = "billing_question"
    ADDRESS_CHANGE = "address_change"
    QUOTE_REQUEST = "quote_request"
    CLAIM_STATUS_FOLLOWUP = "claim_status_followup"  # about an *existing* claim


class Scenario(BaseModel):
    model_config = ConfigDict(frozen=True)

    scenario_id: str
    seed: int
    index: int
    truth: ClaimExtraction
    sent_at: dt.datetime
    channel: Channel
    tone: Tone
    writer: Writer
    date_style: DateStyle
    hazards: tuple[Hazard, ...]
    non_claim_kind: NonClaimKind | None = None
    decoy_reference: str | None = None
    vehicle: str | None = None  # flavour detail for auto claims
    loss_details: str | None = None  # flavour detail used by the writer


# Probabilities. Tuned so roughly a third of claims need follow-up or escalation.
P_NON_CLAIM = 0.10
P_REQUIRED_MISSING = 0.10  # per required field
P_OPTIONAL_MISSING = 0.35  # per optional field
P_INJURY_TRUE = 0.12
P_INJURY_FALSE = 0.48  # remainder: injuries not mentioned
P_HAZARD = {
    Hazard.TYPOS: 0.20,
    Hazard.NON_NATIVE: 0.10,
    Hazard.PROMPT_INJECTION: 0.05,
    Hazard.DECOY_REFERENCE: 0.12,
    Hazard.UNRELATED_QUESTION: 0.10,
    Hazard.HEDGED_AMOUNT: 0.10,
}

_POLICY_PREFIX = {
    LineOfBusiness.AUTO: "AUT",
    LineOfBusiness.HOME: "HOM",
    LineOfBusiness.RENTERS: "RNT",
}

_LOSS_RANGE = {
    IncidentType.COLLISION: (800, 18_000),
    IncidentType.THEFT: (300, 25_000),
    IncidentType.VANDALISM: (200, 6_000),
    IncidentType.GLASS: (150, 1_800),
    IncidentType.WEATHER: (500, 30_000),
    IncidentType.WATER_DAMAGE: (700, 45_000),
    IncidentType.FIRE: (1_500, 120_000),
    IncidentType.OTHER: (100, 5_000),
}

_LOSS_DETAILS = {
    IncidentType.COLLISION: [
        "rear-ended at a light",
        "sideswiped while merging",
        "backed into a pole in a parking lot",
        "T-boned at an intersection",
    ],
    IncidentType.THEFT: [
        "car stolen from driveway overnight",
        "catalytic converter cut off",
        "laptop and bike stolen in a break-in",
        "packages and tools taken from garage",
    ],
    IncidentType.VANDALISM: [
        "windows smashed and paint keyed",
        "tires slashed",
        "graffiti sprayed on the garage door",
        "mailbox and fence destroyed",
    ],
    IncidentType.GLASS: ["rock chip spread across the windshield", "rear window shattered"],
    IncidentType.WEATHER: [
        "hail dented the roof",
        "tree fell during a windstorm",
        "flash flood reached the floorboards",
        "shingles torn off in a storm",
    ],
    IncidentType.WATER_DAMAGE: [
        "pipe burst under the kitchen sink",
        "water heater leaked into the basement",
        "upstairs neighbor's bathtub overflowed",
        "washing machine hose split",
    ],
    IncidentType.FIRE: [
        "kitchen grease fire",
        "electrical fire in the garage",
        "dryer vent fire damaged the laundry room",
    ],
    IncidentType.OTHER: ["something unusual happened"],
}

_VAGUE_DETAILS = {
    LineOfBusiness.AUTO: [
        "something happened to my car and it's damaged",
        "my car isn't in good shape after what happened",
    ],
    LineOfBusiness.HOME: [
        "there's damage at the house and I need someone to look at it",
        "we had an incident at home and some things are ruined",
    ],
    LineOfBusiness.RENTERS: [
        "some of my belongings in the apartment were ruined",
        "I had a loss at my apartment",
    ],
}

_VEHICLES = [
    "2019 Honda Civic",
    "2021 Toyota RAV4",
    "2017 Ford F-150",
    "2022 Tesla Model 3",
    "2015 Subaru Outback",
    "2020 Hyundai Elantra",
    "2018 Chevy Equinox",
    "2023 Kia Telluride",
]

# Real US cities (population and climate spread) so locations read naturally.
_CITIES: tuple[tuple[str, str], ...] = (
    ("Phoenix", "AZ"),
    ("Tucson", "AZ"),
    ("Mesa", "AZ"),
    ("Los Angeles", "CA"),
    ("San Diego", "CA"),
    ("Sacramento", "CA"),
    ("Fresno", "CA"),
    ("Denver", "CO"),
    ("Colorado Springs", "CO"),
    ("Hartford", "CT"),
    ("Miami", "FL"),
    ("Tampa", "FL"),
    ("Orlando", "FL"),
    ("Jacksonville", "FL"),
    ("Atlanta", "GA"),
    ("Savannah", "GA"),
    ("Boise", "ID"),
    ("Chicago", "IL"),
    ("Naperville", "IL"),
    ("Indianapolis", "IN"),
    ("Des Moines", "IA"),
    ("Wichita", "KS"),
    ("Louisville", "KY"),
    ("New Orleans", "LA"),
    ("Baton Rouge", "LA"),
    ("Portland", "ME"),
    ("Baltimore", "MD"),
    ("Boston", "MA"),
    ("Worcester", "MA"),
    ("Detroit", "MI"),
    ("Grand Rapids", "MI"),
    ("Minneapolis", "MN"),
    ("Kansas City", "MO"),
    ("St. Louis", "MO"),
    ("Omaha", "NE"),
    ("Las Vegas", "NV"),
    ("Reno", "NV"),
    ("Newark", "NJ"),
    ("Albuquerque", "NM"),
    ("Buffalo", "NY"),
    ("Rochester", "NY"),
    ("Charlotte", "NC"),
    ("Raleigh", "NC"),
    ("Columbus", "OH"),
    ("Cleveland", "OH"),
    ("Oklahoma City", "OK"),
    ("Tulsa", "OK"),
    ("Portland", "OR"),
    ("Pittsburgh", "PA"),
    ("Philadelphia", "PA"),
    ("Providence", "RI"),
    ("Charleston", "SC"),
    ("Nashville", "TN"),
    ("Memphis", "TN"),
    ("Houston", "TX"),
    ("Austin", "TX"),
    ("Dallas", "TX"),
    ("El Paso", "TX"),
    ("San Antonio", "TX"),
    ("Salt Lake City", "UT"),
    ("Richmond", "VA"),
    ("Virginia Beach", "VA"),
    ("Seattle", "WA"),
    ("Spokane", "WA"),
    ("Milwaukee", "WI"),
)

_SENT_START = dt.datetime(2025, 1, 1, 8, 0, tzinfo=dt.UTC)
_SENT_SPAN_DAYS = 700


def scenario_id(seed: int, index: int) -> str:
    return hashlib.sha256(f"claimcascade:{seed}:{index}".encode()).hexdigest()[:16]


def _digits(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789") for _ in range(n))


def _maybe(rng: random.Random, p_missing: float, value: object) -> object:
    return None if rng.random() < p_missing else value


def sample_scenario(seed: int, index: int, fake: Faker | None = None) -> Scenario:
    rng = random.Random(f"{seed}:{index}")
    fake = fake or Faker("en_US")
    fake.seed_instance(rng.getrandbits(32))

    sent_at = _SENT_START + dt.timedelta(
        days=rng.randrange(_SENT_SPAN_DAYS), minutes=rng.randrange(14 * 60)
    )
    hazards = tuple(h for h, p in P_HAZARD.items() if rng.random() < p)
    channel = rng.choices(list(Channel), weights=[55, 25, 12, 8])[0]
    tone = rng.choice(list(Tone))
    writer = rng.choices(list(Writer), weights=[80, 12, 8])[0]
    date_style = rng.choices(list(DateStyle), weights=[60, 40])[0]

    name = fake.name()
    first, last = name.split(" ")[0], name.split(" ")[-1]
    phone = f"({rng.randint(201, 989)}) 555-01{_digits(rng, 2)}"  # 555-01xx is reserved fiction
    email = f"{first.lower()}.{last.lower()}{rng.randint(1, 99)}@example.com"
    decoy = f"CLM-{_digits(rng, 7)}" if Hazard.DECOY_REFERENCE in hazards else None

    if rng.random() < P_NON_CLAIM:
        truth = ClaimExtraction(
            is_claim=False,
            claimant_name=name,
            contact_phone=_maybe(rng, P_OPTIONAL_MISSING, phone),  # type: ignore[arg-type]
            contact_email=_maybe(rng, P_OPTIONAL_MISSING, email),  # type: ignore[arg-type]
            next_action=derive_next_action(
                is_claim=False,
                injuries_reported=None,
                policy_number=None,
                incident_date=None,
                incident_type=None,
            ),
        )
        return Scenario(
            scenario_id=scenario_id(seed, index),
            seed=seed,
            index=index,
            truth=truth,
            sent_at=sent_at,
            channel=channel,
            tone=tone,
            writer=writer,
            date_style=date_style,
            hazards=tuple(h for h in hazards if h is not Hazard.HEDGED_AMOUNT),
            non_claim_kind=rng.choice(list(NonClaimKind)),
            decoy_reference=decoy,
        )

    lob = rng.choices(list(LineOfBusiness), weights=[60, 30, 10])[0]
    incident_type = rng.choice(INCIDENT_TYPES_BY_LOB[lob])
    incident_date = (
        sent_at
        - dt.timedelta(
            days=rng.choices(
                range(0, 21),
                weights=[20, 25, 12, 8, 6, 5, 5, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            )[0]
        )
    ).date()
    lo, hi = _LOSS_RANGE[incident_type]
    loss = round(rng.randint(lo, hi), -1)
    injury_roll = rng.random()
    injuries = (
        True
        if injury_roll < P_INJURY_TRUE
        else False
        if injury_roll < P_INJURY_TRUE + P_INJURY_FALSE
        else None
    )
    if lob is not LineOfBusiness.AUTO and injuries:
        injuries = injuries if rng.random() < 0.4 else False  # injuries are rarer off the road

    policy_number = f"{_POLICY_PREFIX[lob]}-{_digits(rng, 8)}"
    police_report = (
        f"PR-{incident_date:%Y}-{_digits(rng, 5)}"
        if incident_type in {IncidentType.THEFT, IncidentType.VANDALISM, IncidentType.COLLISION}
        else None
    )

    fields = {
        "policy_number": _maybe(rng, P_REQUIRED_MISSING, policy_number),
        "incident_date": _maybe(rng, P_REQUIRED_MISSING, incident_date),
        "incident_type": _maybe(rng, P_REQUIRED_MISSING, incident_type),
    }
    city, state = rng.choice(_CITIES)
    truth = ClaimExtraction(
        is_claim=True,
        line_of_business=lob,
        claimant_name=name,
        contact_phone=_maybe(rng, P_OPTIONAL_MISSING, phone),  # type: ignore[arg-type]
        contact_email=_maybe(rng, P_OPTIONAL_MISSING, email),  # type: ignore[arg-type]
        incident_city=_maybe(rng, P_OPTIONAL_MISSING, city),  # type: ignore[arg-type]
        incident_state=state,
        injuries_reported=injuries,
        police_report_number=_maybe(rng, P_OPTIONAL_MISSING, police_report),  # type: ignore[arg-type]
        estimated_loss_usd=_maybe(rng, P_OPTIONAL_MISSING, loss),  # type: ignore[arg-type]
        next_action=derive_next_action(
            is_claim=True,
            injuries_reported=injuries,
            policy_number=fields["policy_number"],  # type: ignore[arg-type]
            incident_date=fields["incident_date"],  # type: ignore[arg-type]
            incident_type=fields["incident_type"],  # type: ignore[arg-type]
        ),
        **fields,  # type: ignore[arg-type]
    )
    if truth.incident_city is None:
        truth = truth.model_copy(update={"incident_state": None})

    return Scenario(
        scenario_id=scenario_id(seed, index),
        seed=seed,
        index=index,
        truth=truth,
        sent_at=sent_at,
        channel=channel,
        tone=tone,
        writer=writer,
        date_style=date_style,
        hazards=hazards
        if truth.estimated_loss_usd is not None
        else tuple(h for h in hazards if h is not Hazard.HEDGED_AMOUNT),
        decoy_reference=decoy,
        vehicle=rng.choice(_VEHICLES) if lob is LineOfBusiness.AUTO else None,
        # If the label says the incident type is unknown, the text must not reveal it.
        loss_details=(
            rng.choice(_LOSS_DETAILS[incident_type])
            if truth.incident_type is not None
            else rng.choice(_VAGUE_DETAILS[lob])
        ),
    )


def sample_scenarios(seed: int, count: int, start: int = 0) -> list[Scenario]:
    fake = Faker("en_US")
    return [sample_scenario(seed, i, fake) for i in range(start, start + count)]
