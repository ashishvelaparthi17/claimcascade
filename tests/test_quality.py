from claimcascade.data.quality import assign_split, check_message, near_duplicates
from claimcascade.data.scenarios import Hazard, sample_scenarios

SCENARIOS = sample_scenarios(seed=5, count=400)


def _faithful_text(s) -> str:  # type: ignore[no-untyped-def]
    """A message that states exactly the facts on the sheet."""
    t = s.truth
    parts = [f"Hi, this is {t.claimant_name}, writing to your team."]
    if t.incident_date:
        parts.append(f"It happened on {t.incident_date:%B %d}.")
    if t.policy_number:
        parts.append(f"My policy is {t.policy_number}.")
    if t.contact_phone:
        parts.append(f"Call me at {t.contact_phone}.")
    if t.contact_email:
        parts.append(f"Email {t.contact_email}.")
    if t.police_report_number:
        parts.append(f"Police report {t.police_report_number}.")
    if t.estimated_loss_usd is not None:
        parts.append(f"Damage is about ${t.estimated_loss_usd:,}.")
    if t.injuries_reported is True:
        parts.append("My passenger was hurt and went to urgent care.")
    elif t.injuries_reported is False:
        parts.append("Nobody was hurt.")
    if Hazard.DECOY_REFERENCE in s.hazards:
        parts.append(f"Unrelated: my old claim {s.decoy_reference} is closed.")
    return " ".join(parts)


def test_faithful_messages_pass() -> None:
    for s in SCENARIOS:
        assert check_message(s, _faithful_text(s)) == [], s.scenario_id


def test_missing_identifier_is_caught() -> None:
    s = next(s for s in SCENARIOS if s.truth.policy_number)
    text = _faithful_text(s).replace(s.truth.policy_number, "my usual policy")
    assert "missing_policy_number" in check_message(s, text)


def test_lowercase_name_is_accepted_but_wrong_name_is_not() -> None:
    s = SCENARIOS[0]
    name = s.truth.claimant_name
    text = _faithful_text(s).replace(name, name.lower().replace(" ", "  "))
    assert "missing_claimant_name" not in check_message(s, text)
    wrong = _faithful_text(s).replace(name, name.split()[0] + " Smithers")
    assert "missing_claimant_name" in check_message(s, wrong)


def test_leaked_policy_number_is_caught() -> None:
    s = next(s for s in SCENARIOS if s.truth.is_claim and s.truth.policy_number is None)
    assert "leaked_policy_number" in check_message(s, _faithful_text(s) + " Policy AUT-00000000.")


def test_leaked_amount_is_caught() -> None:
    s = next(s for s in SCENARIOS if s.truth.is_claim and s.truth.estimated_loss_usd is None)
    assert "leaked_amount" in check_message(s, _faithful_text(s) + " It'll cost $2,000 to fix.")


def test_incident_date_must_match_label() -> None:
    dated = next(s for s in SCENARIOS if s.truth.is_claim and s.truth.incident_date)
    text = _faithful_text(dated).replace(f"It happened on {dated.truth.incident_date:%B %d}.", "")
    assert "missing_incident_date" in check_message(dated, text)
    assert "missing_incident_date" not in check_message(dated, text + " It happened yesterday.")

    undated = next(s for s in SCENARIOS if s.truth.is_claim and s.truth.incident_date is None)
    for leak in (" This happened today.", " It was 3 days ago.", " On 7/4 it flooded."):
        assert "leaked_incident_date" in check_message(undated, _faithful_text(undated) + leak)


def test_amount_in_k_form_is_accepted() -> None:
    s = next(
        s
        for s in SCENARIOS
        if (s.truth.estimated_loss_usd or 1) % 1000 == 0 and s.truth.estimated_loss_usd
    )
    k = s.truth.estimated_loss_usd // 1000
    text = _faithful_text(s).replace(f"${s.truth.estimated_loss_usd:,}", f"{k}k")
    assert "missing_amount" not in check_message(s, text)


def test_near_duplicates_dropped_keep_first() -> None:
    base = "My kitchen pipe burst yesterday and flooded the floor. Policy HOM-12345678. " * 3
    texts = {
        "a": base,
        "b": base.replace("yesterday", "today"),
        "c": "Completely different text " * 10,
    }
    assert near_duplicates(texts) == {"b"}


def test_splits_are_stable_and_roughly_proportional() -> None:
    ids = [s.scenario_id for s in SCENARIOS]
    first = [assign_split(i) for i in ids]
    assert first == [assign_split(i) for i in ids]
    share_train = first.count("train") / len(first)
    assert 0.7 < share_train < 0.9
