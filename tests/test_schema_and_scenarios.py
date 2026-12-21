import datetime as dt

import pytest
from pydantic import ValidationError

from claimcascade.data.prompts import render_user_prompt
from claimcascade.data.scenarios import Hazard, sample_scenario, sample_scenarios
from claimcascade.schema import (
    ClaimExtraction,
    IncidentType,
    NextAction,
    derive_next_action,
    is_consistent,
)

SCENARIOS = sample_scenarios(seed=123, count=600)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"is_claim": False, "injuries_reported": True}, NextAction.NOT_A_CLAIM),
        (
            {"is_claim": True, "injuries_reported": True, "policy_number": None},
            NextAction.ESCALATE_INJURY,
        ),
        (
            {"is_claim": True, "injuries_reported": None, "policy_number": None},
            NextAction.REQUEST_MISSING_INFO,
        ),
        ({"is_claim": True, "injuries_reported": False}, NextAction.CREATE_CLAIM),
    ],
)
def test_derive_next_action(kwargs: dict, expected: NextAction) -> None:
    base = {
        "injuries_reported": None,
        "policy_number": "AUT-12345678",
        "incident_date": dt.date(2026, 1, 2),
        "incident_type": IncidentType.COLLISION,
    }
    assert derive_next_action(**{**base, **kwargs}) is expected


def test_extraction_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        ClaimExtraction(is_claim=False, next_action=NextAction.NOT_A_CLAIM, bogus=1)  # type: ignore[call-arg]


def test_sampling_is_deterministic() -> None:
    a = sample_scenario(7, 99)
    b = sample_scenario(7, 99)
    assert a == b
    assert sample_scenario(7, 100) != a


def test_every_label_is_self_consistent() -> None:
    assert all(is_consistent(s.truth) for s in SCENARIOS)


def test_label_mix_covers_every_action() -> None:
    actions = {s.truth.next_action for s in SCENARIOS}
    assert actions == set(NextAction)


def test_unknown_incident_type_is_described_vaguely() -> None:
    vague = [s for s in SCENARIOS if s.truth.is_claim and s.truth.incident_type is None]
    assert vague, "sampler should produce some claims with an unknown incident type"
    for s in vague:
        prompt = render_user_prompt(s)
        assert "incident type:" not in prompt
        assert "described only vaguely" in prompt


def test_missing_fields_never_reach_the_prompt() -> None:
    for s in SCENARIOS:
        prompt = render_user_prompt(s)
        t = s.truth
        if t.policy_number is None:
            assert "Policy number:" not in prompt
        if t.contact_phone is None:
            assert "phone number:" not in prompt.lower().replace("callback ", "")
        if t.estimated_loss_usd is None:
            assert "Estimated loss" not in prompt
            assert Hazard.HEDGED_AMOUNT not in s.hazards


def test_location_is_all_or_nothing() -> None:
    for s in SCENARIOS:
        assert (s.truth.incident_city is None) == (s.truth.incident_state is None)


def test_non_claims_carry_no_claim_fields() -> None:
    for s in (s for s in SCENARIOS if not s.truth.is_claim):
        t = s.truth
        assert t.policy_number is None and t.incident_date is None and t.incident_type is None
        assert s.non_claim_kind is not None
