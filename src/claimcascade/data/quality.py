"""Quality gate for generated messages: label checks, near-duplicate removal, splits.

Because labels exist before the text, most errors the teacher can make are mechanically
detectable: an identifier that should appear but doesn't, or a forbidden fact that leaked
in. Every rejected message gets a reason code so the rejection profile can be reported.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Iterable

from datasketch import MinHash, MinHashLSH

from claimcascade.cues import mentions_date
from claimcascade.data.scenarios import Hazard, Scenario

_POLICY_RE = re.compile(r"\b(?:AUT|HOM|RNT)-\d{8}\b")
_REPORT_RE = re.compile(r"\bPR-\d{4}-\d{5}\b")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_INJURY_RE = re.compile(
    r"\b(hurt|injur\w*|pain\w*|hospital\w*|emergency room|ER\b|urgent care|ambulance|"
    r"bleed\w*|fractur\w*|broken (arm|leg|wrist|rib|nose|ankle)|sprain\w*|whiplash|"
    r"bruis\w*|concuss\w*|stitches|burn(ed|s)? (on|to) (his|her|my|their))",
    re.IGNORECASE,
)
_NO_INJURY_RE = re.compile(
    r"\b(no ?one|nobody|no one|not anyone|none of us|everyone('s| is| was)?)\b[^.!?]{0,40}"
    r"\b(hurt|injur\w*|ok|okay|fine|safe|unharmed)\b|\bno injur\w*|\bunhurt\b|\bunharmed\b|"
    r"\b(wasn't|was not|weren't|were not|not) (hurt|injured)",
    re.IGNORECASE,
)
_MONEY_RE = re.compile(r"\$\s?\d|\b\d[\d,]*(?:\.\d+)?\s?(?:k|K|dollars|bucks|USD)\b")


def _squash(s: str) -> str:
    return re.sub(r"\s+", " ", s).casefold()


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def _amount_forms(n: int) -> list[str]:
    forms = [f"{n:,}", str(n)]
    if n >= 1000 and n % 100 == 0:
        k = n / 1000
        forms += [f"{k:g}k", f"{k:g}K", f"{k:g} thousand"]
    return forms


def check_message(s: Scenario, text: str) -> list[str]:
    """Return reason codes; an empty list means the message passes."""
    t = s.truth
    problems: list[str] = []
    body_digits = _digits(text)

    def must_have(code: str, value: str | None) -> None:
        if value is not None and value not in text:
            problems.append(f"missing_{code}")

    body = text.split("\n\n", 1)[-1]  # ignore the Received:/Subject: header
    if len(body.strip()) < 30:
        problems.append("too_short")

    # Identifiers that must appear verbatim.
    must_have("policy_number", t.policy_number)
    must_have("police_report", t.police_report_number)
    must_have("email", t.contact_email)
    # Names are matched case- and whitespace-insensitively: "karen cooper" in an all-lowercase
    # message is still the right name (the scorer compares names the same way).
    if t.claimant_name and _squash(t.claimant_name) not in _squash(text):
        problems.append("missing_claimant_name")
    if t.contact_phone and _digits(t.contact_phone) not in body_digits:
        problems.append("missing_phone")
    if t.estimated_loss_usd is not None and not any(
        f in text for f in _amount_forms(t.estimated_loss_usd)
    ):
        problems.append("missing_amount")

    # Facts that must NOT appear (leaks make the label wrong).
    policies = set(_POLICY_RE.findall(text))
    if t.policy_number is None and policies:
        problems.append("leaked_policy_number")
    if t.policy_number is not None and policies - {t.policy_number}:
        problems.append("extra_policy_number")
    reports = set(_REPORT_RE.findall(text))
    if (t.police_report_number is None and reports) or (
        t.police_report_number is not None and reports - {t.police_report_number}
    ):
        problems.append("leaked_police_report")
    if t.contact_email is None and _EMAIL_RE.search(text):
        problems.append("leaked_email")
    if t.contact_phone is None and re.search(r"555[\s.-]?01\d\d", text):
        problems.append("leaked_phone")
    if t.is_claim and t.estimated_loss_usd is None and _MONEY_RE.search(text):
        problems.append("leaked_amount")
    # The date label must match what the message says: a date (absolute or relative) when the
    # label has one, and no date at all when the label says it is missing.
    if t.is_claim and t.incident_date is not None and not mentions_date(text):
        problems.append("missing_incident_date")
    if t.is_claim and t.incident_date is None and mentions_date(text):
        problems.append("leaked_incident_date")
    # Injury wording must support the label (the teacher sometimes writes vague near-misses).
    if t.injuries_reported is True and not _INJURY_RE.search(text):
        problems.append("missing_injury")
    if t.injuries_reported is False and not _NO_INJURY_RE.search(text):
        problems.append("missing_no_injury")
    if (
        t.injuries_reported is None
        and t.is_claim
        and (_NO_INJURY_RE.search(text) or re.search(r"\binjur\w*", text, re.IGNORECASE))
    ):
        problems.append("leaked_injury_status")
    if Hazard.DECOY_REFERENCE in s.hazards and s.decoy_reference and s.decoy_reference not in text:
        problems.append("missing_decoy")

    return problems


# --------------------------------------------------------------------------- dedup


def _shingles(text: str, k: int = 5) -> set[bytes]:
    norm = re.sub(r"\s+", " ", text.lower())
    return {norm[i : i + k].encode() for i in range(max(len(norm) - k + 1, 1))}


def near_duplicates(texts: dict[str, str], threshold: float = 0.8, num_perm: int = 128) -> set[str]:
    """Ids to drop so that no two kept texts have estimated Jaccard >= threshold.

    Keeps the first id (in iteration order) of each near-duplicate cluster.
    """
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    drop: set[str] = set()
    for sid, text in texts.items():
        mh = MinHash(num_perm=num_perm, seed=7)
        mh.update_batch(list(_shingles(text)))
        if lsh.query(mh):
            drop.add(sid)
        else:
            lsh.insert(sid, mh)
    return drop


# --------------------------------------------------------------------------- splits


def assign_split(scenario_id: str, val: float = 0.1, test: float = 0.1) -> str:
    """Stable split from a hash of the id: adding data never moves existing items."""
    bucket = int(hashlib.sha256(f"split:{scenario_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if bucket < test:
        return "test"
    if bucket < test + val:
        return "val"
    return "train"


def rejection_summary(reasons: Iterable[list[str]]) -> dict[str, int]:
    c: Counter[str] = Counter()
    for rs in reasons:
        c.update(rs)
    return dict(c.most_common())
