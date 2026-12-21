"""Text cues shared by the data quality gate and the inference-time grounding check."""

from __future__ import annotations

import re

_WEEKDAY = r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
_MONTH = (
    r"(january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?"
)

# Anything in a message that says when a loss happened: relative ("yesterday", "last Tuesday",
# "3 days ago", "just happened") or absolute ("July 7", "7/7/2026", "2026-07-07").
DATE_CUE_RE = re.compile(
    rf"\b(today|tonight|this (morning|afternoon|evening)|yesterday|earlier|just (now|happened)|"
    rf"last (night|week|weekend|{_WEEKDAY})|(over|this) the weekend|the \d{{1,2}}(st|nd|rd|th)\b|"
    rf"(on|this|past) {_WEEKDAY}|{_WEEKDAY},? {_MONTH}|"
    rf"\w+ (minutes?|hours?|days?|weeks?) ago|"
    rf"{_MONTH} \d{{1,2}}(st|nd|rd|th)?\b|\d{{1,2}}(st|nd|rd|th)? (of )?{_MONTH}|"
    rf"\d{{1,2}}/\d{{1,2}}(/\d{{2,4}})?|\d{{4}}-\d{{2}}-\d{{2}})",
    re.IGNORECASE,
)


def message_body(text: str) -> str:
    """The message without its "Received:" / "Subject:" header."""
    return text.split("\n\n", 1)[-1]


def mentions_date(text: str) -> bool:
    return DATE_CUE_RE.search(message_body(text)) is not None
