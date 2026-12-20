"""Pure month arithmetic and period resolution. No pandas, no I/O.

Two kinds of window, deliberately different (document in the README):

* Named relative periods (`last_month`, `last_3_months`, `last_6_months`) end at the
  PREVIOUS calendar month. With today = 2025-12-31, `last_month` is 2025-11 (spec).
* Lookback windows (`months=N` on the trend / income-vs-expense charts) end at the
  CURRENT month, so the most recent data is shown.

`all` is the full range of the user's data.
"""

from __future__ import annotations

import re
from calendar import monthrange
from dataclasses import dataclass
from datetime import date

MAX_LOOKBACK = 24
MONTH_NAMES = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)
RELATIVE_PERIODS = {"last_month": 1, "last_3_months": 3, "last_6_months": 6}

_YM = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])$")


def parse_ym(ym: str) -> tuple[int, int]:
    m = _YM.match(ym) if isinstance(ym, str) else None
    if not m:
        raise ValueError("Month must look like YYYY-MM")
    return int(m[1]), int(m[2])


def ym_str(year: int, month: int) -> str:
    return f"{year:04d}-{month:02d}"


def month_of(d: date) -> str:
    return ym_str(d.year, d.month)


def add_months(ym: str, n: int) -> str:
    year, month = parse_ym(ym)
    idx = year * 12 + (month - 1) + n
    return ym_str(idx // 12, idx % 12 + 1)


def month_end(ym: str) -> date:
    year, month = parse_ym(ym)
    return date(year, month, monthrange(year, month)[1])


def is_partial(ym: str, today: date) -> bool:
    """True if the month has not finished yet as of `today`."""
    return today < month_end(ym)


def parse_today(value: str) -> date:
    return date.fromisoformat(value)


@dataclass(frozen=True)
class MonthRange:
    """Inclusive range of calendar months, e.g. 2025-09 .. 2025-11."""

    start: str
    end: str

    def __post_init__(self) -> None:
        parse_ym(self.start)
        parse_ym(self.end)
        if self.start > self.end:
            raise ValueError("Range start must not be after range end")

    def months(self) -> list[str]:
        out, cur = [], self.start
        while cur <= self.end:
            out.append(cur)
            cur = add_months(cur, 1)
        return out

    def __contains__(self, ym: str) -> bool:
        return self.start <= ym <= self.end

    def __len__(self) -> int:
        return len(self.months())

    @property
    def label(self) -> str:
        return self.start if self.start == self.end else f"{self.start} to {self.end}"

    @property
    def pretty(self) -> str:
        """Human-readable: 'November 2025', 'Sep–Nov 2025', 'Dec 2024 – Feb 2025'."""
        (y0, m0), (y1, m1) = parse_ym(self.start), parse_ym(self.end)
        if self.start == self.end:
            return f"{MONTH_NAMES[m0 - 1]} {y0}"
        if y0 == y1:
            return f"{MONTH_NAMES[m0 - 1][:3]}–{MONTH_NAMES[m1 - 1][:3]} {y0}"
        return f"{MONTH_NAMES[m0 - 1][:3]} {y0} – {MONTH_NAMES[m1 - 1][:3]} {y1}"


def resolve_period(
    period: str,
    today: date,
    data_start: str | None = None,
    data_end: str | None = None,
) -> MonthRange:
    """Turn a named period into a month range (see module docstring)."""
    if period == "all":
        if not (data_start and data_end):
            raise ValueError("'all' needs the data bounds")
        return MonthRange(data_start, data_end)
    n = RELATIVE_PERIODS.get(period)
    if n is None:
        raise ValueError("Unknown period")
    end = add_months(month_of(today), -1)
    return MonthRange(add_months(end, -(n - 1)), end)


def lookback(n_months: int, today: date) -> MonthRange:
    """The last `n_months` months ending at the current month (inclusive)."""
    if not 1 <= n_months <= MAX_LOOKBACK:
        raise ValueError(f"months must be between 1 and {MAX_LOOKBACK}")
    end = month_of(today)
    return MonthRange(add_months(end, -(n_months - 1)), end)


def explicit(start: str, end: str | None = None) -> MonthRange:
    """A caller-specified month or month range (used by query_transactions)."""
    return MonthRange(start, end or start)
