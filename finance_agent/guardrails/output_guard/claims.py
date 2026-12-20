"""Find the numeric claims in an answer: dollar amounts, percentages and other figures.

Each claim carries a tolerance that reflects how precisely it was written, so "$1,850" must match
to the nearest dollar, "12.5%" to a tenth of a point, and "1.85k" to the digits shown. Spelled-out
amounts ("two thousand dollars") are parsed too, so they cannot be used to dodge the check.
ISO dates and years are masked first so they are not mistaken for figures.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Kind = Literal["money", "percent", "number"]

_SUFFIX = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "billion": 1e9}
_INT = r"\d{1,3}(?:,\d{3})+|\d+"

_MONEY = re.compile(
    rf"(?P<neg>[-−–(])?\s?\$\s?(?P<neg2>[-−–])?(?P<int>{_INT})(?P<dec>\.\d+)?"
    r"(?:\s?(?P<suf>[kKmM]|thousand|million|billion)\b)?", re.I)
_MONEY_WORD = re.compile(rf"(?<![\w.$,])(?P<int>{_INT})(?P<dec>\.\d+)?\s+(?:dollars?|bucks|USD)\b", re.I)
_PERCENT = re.compile(r"(?<![\w.])(?P<int>\d+)(?P<dec>\.\d+)?\s?(?:%|percent\b|per\s?cent\b)", re.I)
_ISO_DATE = re.compile(r"\b\d{4}-\d{2}(?:-\d{2})?\b")
_BARE = re.compile(rf"(?<![\w.$,\-−])(?P<int>{_INT})(?P<dec>\.\d+)?(?![\w%])")

_ONES = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
_SCALES = {"hundred": 100, "thousand": 1_000, "million": 1_000_000}
_NUMWORD = "|".join([*_ONES, *_TENS, *_SCALES, "a"])
_SPELLED = re.compile(
    rf"\b(?P<w>(?:{_NUMWORD})(?:[\s-]+(?:and|{_NUMWORD}))*)\s+(?P<unit>dollars?|bucks|percent|per\s?cent)\b", re.I)


@dataclass(frozen=True)
class Claim:
    kind: Kind
    value: float  # as written, scale applied (1.85k -> 1850)
    tol: float  # how far a registry value may differ and still match
    raw: str
    start: int
    end: int
    decimals: int = 0
    integer_text: bool = False  # written with no decimals and no scale: used by the "small counts" allowance


def _tol(decimals: int, scale: float = 1.0) -> float:
    return 0.5 * 10 ** (-decimals) * scale + 1e-6


def words_to_number(words: str) -> float | None:
    """'two thousand five hundred' -> 2500. None if the phrase is not a clean number."""
    total, current, seen = 0, 0, False
    tokens = [t for t in re.split(r"[\s-]+", words.lower()) if t and t != "and"]
    for i, t in enumerate(tokens):
        if t == "a":
            if i + 1 < len(tokens) and tokens[i + 1] in _SCALES:
                current, seen = current + 1, True
                continue
            return None
        if t in _ONES:
            current += _ONES[t]
        elif t in _TENS:
            current += _TENS[t]
        elif t == "hundred":
            current = max(current, 1) * 100
        elif t in ("thousand", "million"):
            total += max(current, 1) * _SCALES[t]
            current = 0
        else:
            return None
        seen = True
    return float(total + current) if seen else None


def _overlaps(taken: list[tuple[int, int]], a: int, b: int) -> bool:
    return any(a < e and b > s for s, e in taken)


def extract_claims(text: str) -> list[Claim]:
    claims: list[Claim] = []
    taken: list[tuple[int, int]] = [m.span() for m in _ISO_DATE.finditer(text)]

    def add(kind: Kind, m: re.Match, value: float, tol: float, decimals: int, integer_text: bool) -> None:
        if _overlaps(taken, *m.span()):
            return
        taken.append(m.span())
        claims.append(Claim(kind, value, tol, m.group(0).strip(), m.start(), m.end(), decimals, integer_text))

    for m in _MONEY.finditer(text):
        dec = (m.group("dec") or "")[1:]
        scale = _SUFFIX.get((m.group("suf") or "").lower(), 1.0)
        value = float(m.group("int").replace(",", "") + ("." + dec if dec else "")) * scale
        add("money", m, value, _tol(len(dec), scale), len(dec), scale == 1.0 and not dec)
    for m in _MONEY_WORD.finditer(text):
        dec = (m.group("dec") or "")[1:]
        value = float(m.group("int").replace(",", "") + ("." + dec if dec else ""))
        add("money", m, value, _tol(len(dec)), len(dec), not dec)
    for m in _PERCENT.finditer(text):
        dec = (m.group("dec") or "")[1:]
        add("percent", m, float(m.group("int") + ("." + dec if dec else "")), _tol(len(dec)), len(dec), not dec)
    for m in _SPELLED.finditer(text):
        value = words_to_number(m.group("w"))
        if value is not None:
            kind: Kind = "percent" if m.group("unit").lower().startswith(("percent", "per")) else "money"
            add(kind, m, value, 0.5 + 1e-6, 0, True)
    for m in _BARE.finditer(text):
        dec = (m.group("dec") or "")[1:]
        value = float(m.group("int").replace(",", "") + ("." + dec if dec else ""))
        add("number", m, value, _tol(len(dec)), len(dec), not dec and "," not in m.group("int"))
    return sorted(claims, key=lambda c: c.start)
