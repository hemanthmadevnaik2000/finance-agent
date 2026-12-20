"""Confidence gating from the data, not from the model's tone.

  * every tool came back empty -> the answer must name a period that does have data, or it is replaced;
  * a tool failed -> the answer must admit it;
  * the latest month is still in progress -> say so;
  * very little data behind the figures -> say so.

Each rule either appends one fixed sentence or asks for the deterministic template.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from ...contracts import Flag, ToolResult, UserProfile

CAVEAT_PARTIAL = "The most recent month is still in progress, so its total may grow."
CAVEAT_FAILED = "I couldn't complete part of your request."
CAVEAT_THIN = "Note: this is based on limited data, so treat it as a rough picture."
MIN_MONTHS, MIN_TRANSACTIONS = 2, 5
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September",
           "October", "November", "December")
_ADMITS = re.compile(r"couldn'?t|could not|unable|wasn'?t able|was not able|sorry|didn'?t work|failed", re.I)


def _month_name(code: str) -> str:
    try:
        return f"{_MONTHS[int(code[5:7]) - 1]} {code[:4]}"
    except (ValueError, IndexError):
        return code


@dataclass
class Gate:
    use_template: bool = False
    text: str = ""
    flags: list[str] = field(default_factory=list)


def gate(text: str, results: Sequence[ToolResult], profile: UserProfile) -> Gate:
    out = Gate(text=text)
    if not results:
        return out
    ok = [r for r in results if r.ok]
    informative = [r for r in ok if not r.empty]

    if not informative and ok:  # nothing but "no data" answers
        months = sorted({m for r in ok for m in r.suggest_periods})
        mentioned = any(_month_name(m).lower() in text.lower() or m in text for m in months)
        if months and not mentioned:
            return Gate(True, text, [Flag.LOW_CONFIDENCE.value])

    extra: list[str] = []
    if any(not r.ok for r in results) and not _ADMITS.search(text):
        extra.append(CAVEAT_FAILED)
    if any(r.for_llm.get("month_in_progress") for r in informative) and "in progress" not in text.lower():
        extra.append(CAVEAT_PARTIAL)
    counts = [r.for_llm["transaction_count"] for r in informative if isinstance(r.for_llm.get("transaction_count"), int)]
    thin = informative and (len(profile.months_with_data) < MIN_MONTHS or (counts and min(counts) < MIN_TRANSACTIONS))
    if thin and "limited data" not in text.lower():
        extra.append(CAVEAT_THIN)
    if extra:
        out.text = f"{text} {' '.join(extra)}".strip()
        out.flags.append(Flag.LOW_CONFIDENCE.value)
    return out
