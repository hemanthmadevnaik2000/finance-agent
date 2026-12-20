"""The facts an answer is allowed to state: everything in this request's tool results, plus values our
own code derives from them (sums of listed amounts, differences between neighbouring months, shares of a
total). Nothing from the model's text and nothing from the profile goes in: the profile is context, and
tool results are the ground truth.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date

from ...contracts import ParentCategory, ToolResult, UserProfile

_AMOUNT_KEYS = ("value", "amount", "spend", "income", "expense", "net", "rolling_avg_3m")
_MONTH_CODE = re.compile(r"\b(\d{4})-(\d{2})\b")
_RANGE = re.compile(r"\b(\d{4}-\d{2}) to (\d{4}-\d{2})\b")
MAX_NUMBERS = 600
_MONTH_NAMES = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_ASKED_MONTH = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?,?\s+((?:19|20)\d{2})\b", re.I)


def _month_index(code: str) -> int:
    y, m = code.split("-")
    return int(y) * 12 + int(m) - 1


def _code(index: int) -> str:
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def months_between(a: str, b: str) -> list[str]:
    lo, hi = sorted((_month_index(a), _month_index(b)))
    return [_code(i) for i in range(lo, min(hi, lo + 120) + 1)]


@dataclass
class Registry:
    numbers: list[float] = field(default_factory=list)
    months: set[str] = field(default_factory=set)  # "YYYY-MM" the answer may mention
    categories: set[str] = field(default_factory=set)  # parent categories the answer may mention
    years: set[int] = field(default_factory=set)

    @property
    def month_numbers(self) -> set[int]:
        return {int(m[5:7]) for m in self.months}


def _walk(obj, nums: list[float], strs: list[str], rows: list[list[dict]]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        nums.append(float(obj))
    elif isinstance(obj, str):
        strs.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _walk(v, nums, strs, rows)
    elif isinstance(obj, (list, tuple)):
        if obj and all(isinstance(i, dict) for i in obj):
            rows.append(list(obj))
        nums.append(float(len(obj)))  # "3 categories", "2 months with a deficit"
        for v in obj:
            _walk(v, nums, strs, rows)


def _derived(rows: list[list[dict]], totals: list[float]) -> list[float]:
    out: list[float] = []
    for table in rows:
        for key in _AMOUNT_KEYS:
            col = [r[key] for r in table if isinstance(r.get(key), (int, float)) and not isinstance(r.get(key), bool)]
            if len(col) < 2:
                continue
            run = 0.0
            for i, v in enumerate(col):  # "the top three together", "the first two"
                run += v
                if i:
                    out.append(run)
            for a, b in zip(col, col[1:]):  # month-over-month change, in dollars and percent
                out.append(b - a)
                if a:
                    out.append(100 * (b - a) / a)
            for t in totals:  # share of a total
                if t:
                    out.extend(100 * v / t for v in col)
    return out


def build_registry(results: Sequence[ToolResult], profile: UserProfile, today: date | None = None,
                   asked: str = "") -> Registry:
    """`asked` is the user's own prompt: a month they named ("March 2025") may be repeated back to them
    ("no data for March 2025") even when no tool result lists it. Figures are never taken from it."""
    reg = Registry()
    nums: list[float] = []
    strs: list[str] = []
    rows: list[list[dict]] = []
    totals: list[float] = []
    for r in results:
        if not r.ok:
            continue
        _walk(r.for_llm, nums, strs, rows)
        for k, v in r.for_llm.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and "total" in k and v > 0:
                totals.append(float(v))
        strs.extend(r.suggest_periods)
    nums.extend(_derived(rows, totals))
    reg.numbers = nums[:MAX_NUMBERS]

    for s in strs:
        for a, b in _RANGE.findall(s):
            reg.months.update(months_between(a, b))
        reg.months.update(f"{y}-{m}" for y, m in _MONTH_CODE.findall(s))
        up = s.strip().upper().replace(" ", "_")
        if up in {c.value for c in ParentCategory}:
            reg.categories.add(up)

    # Whatever the user has data for may be named; it is their own data.
    reg.categories.update(profile.categories)
    if profile.date_min and profile.date_max:
        reg.months.update(months_between(profile.date_min[:7], profile.date_max[:7]))
    reg.months.update(profile.months_with_data)
    for name, year in _ASKED_MONTH.findall(asked or ""):
        reg.months.add(f"{int(year):04d}-{_MONTH_NAMES.index(name[:3].lower()) + 1:02d}")
    reg.months.update(f"{y}-{m}" for y, m in _MONTH_CODE.findall(asked or ""))
    reg.years = {int(m[:4]) for m in reg.months}
    if today:
        reg.years.add(today.year)
    return reg
