"""Deterministic keyword router: prompt -> intent -> fixed tool calls.

Two jobs: it drives the mock model (MOCK_LLM=1) and it is the fallback when the real LLM
is down or keeps returning malformed output. It produces plain `(tool name, arguments)`
pairs; the tool layer validates and runs them like any model-issued call, so this path
exercises the real dispatch code. It never touches data and never sees other users.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december")
_MONTH_RE = re.compile(r"\b(" + "|".join(MONTHS) + r"|" + "|".join(m[:3] for m in MONTHS) + r")\b(?:\s+(\d{4}))?", re.I)

CATEGORY_PATTERNS: dict[str, re.Pattern[str]] = {
    cat: re.compile(rf"\b(?:{pat})\b", re.I) for cat, pat in {
        "FOOD": r"food|grocer\w*|restaurants?|dining|eating|coffee|takeout|meals?",
        "TRAVEL": r"travel\w*|flights?|hotels?|trips?|vacations?|airlines?",
        "HOUSING": r"housing|rent|mortgage|utilit\w+",
        "TRANSPORT": r"transport\w*|uber|taxi|commute|fuel|gas|transit|parking",
        "SHOPPING": r"shopping|clothes|clothing|retail",
        "ENTERTAINMENT": r"entertainment|movies?|streaming|concerts?|games?",
        "HEALTH": r"health|doctors?|pharmacy|gym|medical|dental",
        "PETS": r"pets?|vet|dogs?|cats?",
        "EDUCATION": r"education|tuition|school|courses?|books",
        "FINANCE": r"fees?|interest|insurance|bank\s+charges?",
    }.items()
}


@dataclass(frozen=True)
class ToolCallSpec:
    name: str
    args: dict


@dataclass(frozen=True)
class RoutePlan:
    intent: str
    calls: tuple[ToolCallSpec, ...] = ()
    period: str | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)


def _category(text: str) -> str | None:
    for cat, pattern in CATEGORY_PATTERNS.items():
        if pattern.search(text):
            return cat
    return None


def _period(text: str, default: str) -> str:
    if re.search(r"last\s+month|previous\s+month|past\s+month", text):
        return "last_month"
    if re.search(r"(last|past)\s+(3|three)\s+months?|last\s+quarter|past\s+quarter", text):
        return "last_3_months"
    if re.search(r"(last|past)\s+(6|six)\s+months?|half\s+a?\s*year", text):
        return "last_6_months"
    if re.search(r"all\s+time|ever\b|overall|since\s+the\s+beginning|this\s+year|so\s+far", text):
        return "all"
    return default


def _explicit_month(text: str, today_year: int, today_month: int) -> str | None:
    """'March 2025' -> '2025-03'. A month without a year means the most recent such month."""
    m = _MONTH_RE.search(text)
    if not m:
        return None
    word = m.group(1).lower()
    idx = next(i for i, name in enumerate(MONTHS, 1) if name.startswith(word[:3]))
    if word == "may" and not m.group(2) and not re.search(r"\b(in|for|during|of)\s+may\b", text):
        return None  # "may" is usually a verb
    year = int(m.group(2)) if m.group(2) else (today_year if idx <= today_month else today_year - 1)
    return f"{year:04d}-{idx:02d}"


def _has(text: str, *patterns: str) -> bool:
    return any(re.search(p, text) for p in patterns)


def route(prompt: str, today: str = "2025-12-31", top_category: str | None = None) -> RoutePlan:
    """Map a prompt to a plan. `top_category` (from the cached profile) lets a full report
    include a subcategory chart without asking the data first."""
    text = " " + " ".join(prompt.lower().split()) + " "
    ty, tm = int(today[:4]), int(today[5:7])
    cat = _category(text)
    month = _explicit_month(text, ty, tm)
    P = ToolCallSpec

    if _has(text, r"full\s+(financial\s+)?report", r"\boverview\b", r"complete\s+(financial\s+)?(report|picture)",
            r"everything\s+about\s+my\s+(money|finances|spending)", r"financial\s+(report|summary|health)"):
        calls = [
            P("get_financial_summary", {"period": "last_3_months"}),
            P("plot_monthly_spending_trend", {"months": 6}),
            P("plot_category_breakdown", {"period": "last_3_months"}),
            P("plot_income_vs_expense", {"months": 6}),
        ]
        if top_category and top_category != "INCOME":
            calls.append(P("plot_top_subcategories", {"parent_category": top_category, "period": "last_3_months"}))
        return RoutePlan("report", tuple(calls), "last_3_months")

    if month and not _has(text, r"\btrend\b"):
        args: dict = {"start_month": month, "group_by": "category" if not cat else "none"}
        if cat:
            args["category"] = cat
        return RoutePlan("month_lookup", (P("query_transactions", args),), month)

    if _has(text, r"\bsav(e|ing|ings|ed)\b", r"\bincome\b", r"\bearn", r"\bafford\b", r"\bnet\b",
            r"\bsalary\b", r"vs\.?\s+expens", r"versus", r"living\s+within", r"overspend"):
        period = _period(text, "last_6_months")
        return RoutePlan("saving", (
            P("plot_income_vs_expense", {"months": 6}),
            P("get_financial_summary", {"period": period if period != "last_month" else "last_3_months"}),
        ), period)

    if _has(text, r"\btrend\b", r"over\s+time", r"month\s+by\s+month", r"\bmonthly\b", r"how\s+has\s+my",
            r"changed", r"history", r"going\s+up", r"going\s+down"):
        args = {"months": 6}
        if cat:
            args["category_filter"] = cat
        return RoutePlan("trend", (P("plot_monthly_spending_trend", args),), "last_6_months")

    if cat:
        period = _period(text, "last_3_months")
        return RoutePlan("category", (
            P("plot_top_subcategories", {"parent_category": cat, "period": period}),
        ), period)

    if _has(text, r"\bmost\b", r"biggest", r"\btop\b", r"largest", r"highest", r"where\s+(does|is|did)\s+my\s+money",
            r"breakdown", r"break\s+down", r"categor", r"\bspend(ing)?\b", r"\bspent\b"):
        period = _period(text, "last_3_months")
        return RoutePlan("breakdown", (
            P("plot_category_breakdown", {"period": period}),
        ), period)

    return RoutePlan("unknown", (), None)
