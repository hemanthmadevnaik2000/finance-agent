"""Check every figure and date in the answer against the registry built from this request's tool results.

Figures: amounts to the nearest dollar, percentages to the digits shown. Entities: months (with or
without a year) must lie in the user's data span or have been asked about; a category named next to a
figure must be one the user actually has. A figure can be ungrounded without being "wrong" in the
world; the rule is that the model may only repeat what the tools returned.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ...contracts import ParentCategory
from .claims import Claim, extract_claims
from .registry import Registry

MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december")
_NAMES = "|".join(m.capitalize() for m in MONTHS) + "|" + "|".join(m[:3].capitalize() for m in MONTHS) + "|Sept"
_MONTH = re.compile(rf"\b(?P<name>{_NAMES})\b\.?(?:\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\b)?(?:,?\s+(?P<year>(?:19|20)\d{{2}})\b)?")
# INCOME and FINANCE are everyday words ("your income", "your finances"), so they are not entity-checked
_ENTITY_CATEGORIES = [c.value for c in ParentCategory if c.value not in ("INCOME", "FINANCE")]
_CATEGORY = re.compile(r"\b(" + "|".join(_ENTITY_CATEGORIES) + r")S?\b", re.I)
_COUNT_WORDS = re.compile(r"\s*(?:transactions?|purchases?|payments?|charges?|times|visits?|orders?)\b", re.I)
_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9$\"'(\-])|\n+")
_DANGLING = ("and ", "but ", "however", "also", "additionally", "next ", "then ", "this ", "that ", "these ",
             "those ", "it ", "they ", "its ", "their ", "which ")


def _month_number(name: str) -> int:
    return next(i for i, m in enumerate(MONTHS, 1) if m.startswith(name[:3].lower()))


@dataclass
class GroundingReport:
    sentences: list[tuple[int, int]]  # (start, end) of each sentence
    text: str
    claims: int = 0
    bad: list[str] = field(default_factory=list)  # short labels of what failed (figures, never PII)
    bad_sentences: set[int] = field(default_factory=set)

    @property
    def ok(self) -> bool:
        return not self.bad

    @property
    def ratio(self) -> float:
        return len(self.bad) / max(1, self.claims + len(self.bad_entities))

    bad_entities: list[str] = field(default_factory=list)


def split_sentences(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for m in list(_BOUNDARY.finditer(text)) + [None]:
        end = m.start() if m else len(text)
        if text[start:end].strip():
            spans.append((start, end))
        start = m.end() if m else end
    return spans or [(0, len(text))]


def _sentence_of(spans: list[tuple[int, int]], pos: int) -> int:
    for i, (a, b) in enumerate(spans):
        if a <= pos < b:
            return i
    return len(spans) - 1


def matches_registry(claim: Claim, reg: Registry) -> bool:
    v = abs(claim.value)
    return any(abs(v - abs(r)) <= claim.tol + 1e-9 for r in reg.numbers)


def _bare_allowed(claim: Claim, text: str, reg: Registry) -> bool:
    if not claim.integer_text:
        return False
    v = claim.value
    if 1900 <= v <= 2100:
        return int(v) in reg.years
    before = text[max(0, claim.start - 14):claim.start].lower()
    if v <= 31 and any(before.rstrip(" ,.").endswith(m[:3]) or re.search(rf"{m[:3]}\w*\.?\s*$", before)
                       for m in MONTHS):
        return True  # a day of the month
    if v <= 12 and not _COUNT_WORDS.match(text[claim.end:claim.end + 20]):
        return True  # "last 3 months", "top 5", list numbering
    return False


def check_grounding(text: str, reg: Registry) -> GroundingReport:
    spans = split_sentences(text)
    rep = GroundingReport(spans, text)
    claims = extract_claims(text)
    rep.claims = len(claims)
    numeric_sentences: set[int] = set()

    for c in claims:
        idx = _sentence_of(spans, c.start)
        numeric_sentences.add(idx)
        ok = matches_registry(c, reg) or (c.kind == "number" and _bare_allowed(c, text, reg))
        if not ok:
            rep.bad.append(c.raw)
            rep.bad_sentences.add(idx)

    for m in _MONTH.finditer(text):
        name = m.group("name")
        if name == "May" and not (m.group("year") or re.search(r"\b(?:in|of|during|for|since|until|from|through|by)\s+$",
                                                               text[max(0, m.start() - 12):m.start()], re.I)):
            continue  # the verb
        idx = _sentence_of(spans, m.start())
        num = _month_number(name)
        if m.group("year"):
            code, label = f"{int(m.group('year')):04d}-{num:02d}", f"{name} {m.group('year')}"
            good = code in reg.months
        else:
            label, good = name, num in reg.month_numbers
        if not good:
            rep.bad_entities.append(label)
            rep.bad.append(label)
            rep.bad_sentences.add(idx)

    for m in _CATEGORY.finditer(text):
        idx = _sentence_of(spans, m.start())
        code = m.group(1).upper()
        if idx in numeric_sentences and code not in reg.categories:
            rep.bad_entities.append(code)
            rep.bad.append(code.title())
            rep.bad_sentences.add(idx)
    return rep


def drop_bad_sentences(rep: GroundingReport) -> str | None:
    """The answer without its ungrounded sentences, or None if what is left would not read correctly."""
    keep = [rep.text[a:b].strip() for i, (a, b) in enumerate(rep.sentences) if i not in rep.bad_sentences]
    keep = [k for k in keep if k]
    removed = len(rep.bad_sentences)
    if not keep or removed * 2 > len(rep.sentences) or len(" ".join(keep)) < 20:
        return None
    if keep[0].lower().startswith(_DANGLING):
        return None
    return " ".join(keep)
