"""Deterministic answer text from tool results. No model involved.

Used in three places that must agree: the mock LLM (offline runs and tests), the
keyword-router fallback when the LLM is down, and the last step of the output repair
ladder. Every number is copied from a ToolResult, so the text is grounded by
construction. Month codes such as 2025-11 are turned into "November 2025".
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from .contracts import ToolResult
from .periods import MONTH_NAMES, parse_ym

CAVEAT_PARTIAL = "The most recent month is still in progress, so its total may grow."
NOTHING = "I couldn't find any transactions to answer that."
HELP_TEXT = ("I can help with your own spending: for example your spending trend, what you spent the most on, "
             "whether you are saving money, or a breakdown of one category such as food.")


def money(value: float) -> str:
    v = round(float(value))
    return f"-${abs(v):,}" if v < 0 else f"${v:,}"


def pretty_cat(key: str) -> str:
    return str(key).replace("_", " ").title()


def month_name(ym: str) -> str:
    try:
        y, m = parse_ym(ym)
    except ValueError:
        return str(ym)
    return f"{MONTH_NAMES[m - 1]} {y}"


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _empty(r: ToolResult) -> str:
    d = r.for_llm
    cat = d.get("requested_category")
    what = f"{pretty_cat(cat)} spending" if cat and cat != "ALL" else "spending"
    asked = d.get("requested_period")
    if asked and len(str(asked)) == 7:
        when = f" in {month_name(asked)}"
    elif asked and " to " in str(asked):
        first, last = str(asked).split(" to ", 1)
        when = f" from {month_name(first)} to {month_name(last)}"
    else:
        when = f" for {asked}" if asked else ""
    months = r.suggest_periods
    base = f"I couldn't find any {what}{when}."
    if not months:
        return base
    shown = [month_name(m) for m in months[-4:]]
    return f"{base} You do have {what} in {_join(shown)}; I can show any of those."


def _breakdown(d: dict) -> str:
    cats = d["categories"]
    top = cats[0]
    text = (f"In {d['period_label']} you spent {money(d['total_spend'])} in total. Your biggest category was "
            f"{pretty_cat(top['category'])} at {money(top['amount'])}")
    text += f" ({top['share_pct']}% of spending)." if top.get("share_pct") is not None else "."
    rest = [f"{pretty_cat(c['category'])} ({money(c['amount'])})" for c in cats[1:3]]
    return text + (f" Next were {_join(rest)}." if rest else "")


def _trend(d: dict) -> str:
    who = f"{pretty_cat(d['category'])} " if d.get("category") not in (None, "ALL") else ""
    hi, lo = d["highest_month"], d["lowest_month"]
    text = (f"Your {who}spending over {d['period_label']} averaged {money(d['average_monthly_spend'])} a month. "
            f"It peaked in {month_name(hi['month'])} at {money(hi['spend'])} and was lowest in "
            f"{month_name(lo['month'])} at {money(lo['spend'])}.")
    chg = d.get("last_vs_previous_change_pct")
    if chg is not None and not d.get("month_in_progress"):
        text += f" The latest month changed by {chg}% compared with the one before."
    return text


def _income_expense(d: dict) -> str:
    net = d["net_savings"]
    verdict = "Yes, you are saving money" if net > 0 else "No, you are spending more than you earn" if net < 0 \
        else "You are breaking even"
    text = (f"{verdict}. Over {d['period_label']} your income was {money(d['total_income'])} and your expenses "
            f"were {money(d['total_expenses'])}, a net of {money(net)}")
    rate = d.get("savings_rate_pct")
    text += f" (a savings rate of {rate}%)." if rate is not None else "."
    deficits = d.get("months_with_deficit") or []
    if deficits:
        text += f" You spent more than you earned in {_join([month_name(m) for m in deficits])}."
    return text


def _subcategories(d: dict) -> str:
    subs = d["subcategories"]
    parts = [f"{pretty_cat(s['subcategory'])} ({money(s['amount'])})" for s in subs[:3]]
    return (f"Your {pretty_cat(d['parent_category'])} spending in {d['period_label']} was "
            f"{money(d['category_total'])}. The largest parts were {_join(parts)}.")


def _query(d: dict) -> str:
    rows = d["rows"]
    cat = f"{pretty_cat(d['category'])} " if d.get("category") not in (None, "ALL") else ""
    agg = d.get("agg", "sum")
    if d.get("group_by") == "none" and len(rows) == 1:
        v = rows[0]["value"]
        if agg == "count":
            return f"You made {int(v)} {cat}transactions in {d['period_label']}."
        label = "averaged" if agg == "mean" else "totaled"
        return f"Your {cat}spending in {d['period_label']} {label} {money(v)} across {rows[0]['count']} transactions."
    shown = [f"{pretty_cat(r['key'])} ({int(r['value'])} transactions)" if agg == "count"
             else f"{pretty_cat(r['key'])} ({money(r['value'])})" for r in rows[:4]]
    return f"For {d['period_label']}, your {cat}spending by {d['group_by']}: {_join(shown)}."


def _summary(d: dict) -> str:
    text = (f"For {d['period_label']}: income {money(d['income'])}, spending {money(d['spend'])}, "
            f"net {money(d['net'])}")
    if d.get("savings_rate_pct") is not None:
        text += f", a savings rate of {d['savings_rate_pct']}%"
    text += "."
    if d.get("top_category"):
        text += f" Your biggest spending category was {pretty_cat(d['top_category'])}."
    return text


def _availability(d: dict) -> str:
    months = d["months_with_spending"]
    what = f"{pretty_cat(d['category'])} spending" if d.get("category") not in (None, "ALL") else "spending"
    return f"You have {what} recorded in {_join([month_name(m) for m in months[-6:]])}."


_WRITERS = {
    "plot_category_breakdown": _breakdown,
    "plot_monthly_spending_trend": _trend,
    "plot_income_vs_expense": _income_expense,
    "plot_top_subcategories": _subcategories,
    "query_transactions": _query,
    "get_financial_summary": _summary,
    "get_period_availability": _availability,
}


def compose(results: Sequence[ToolResult], *, charts: int = 0) -> str:
    """One short paragraph per successful tool result, empty results explained, errors admitted."""
    parts: list[str] = []
    partial = False
    failed = False
    for r in results:
        if not r.ok:
            failed = True
            continue
        if r.empty:
            parts.append(_empty(r))
            continue
        write = _WRITERS.get(r.tool)
        if write is None:
            continue
        try:
            parts.append(write(r.for_llm))
        except (KeyError, TypeError, IndexError, ValueError):
            failed = True
            continue
        partial = partial or bool(r.for_llm.get("month_in_progress"))
    if not parts:
        return NOTHING + (" Something went wrong while looking that up, so please try again." if failed else "")
    text = " ".join(parts)
    if partial:
        text += " " + CAVEAT_PARTIAL
    if failed:
        text += " I couldn't complete part of your request."
    if charts:
        text += " I've saved the chart" + ("s" if charts > 1 else "") + " for you."
    return text


# --- how tool results travel to the model and back ----------------------------------------
_OPEN, _CLOSE = "<tool_data", "</tool_data>"


def encode_tool_result(r: ToolResult) -> str:
    """Text for a ToolMessage. Delimited as data, with '<' escaped so a merchant name cannot close the tag."""
    body = json.dumps(
        {"ok": r.ok, "empty": r.empty, "data": r.for_llm, "suggest_periods": r.suggest_periods,
         "charts_created": len(r.chart_paths)},
        ensure_ascii=True, separators=(",", ":"),
    ).replace("<", "\\u003c")
    return f'{_OPEN} tool="{r.tool}">{body}{_CLOSE}'


def decode_tool_result(tool: str, content: object) -> ToolResult | None:
    """Inverse of encode_tool_result, used by the mock model and tests. None if it is not our format."""
    text = content if isinstance(content, str) else ""
    start, end = text.find(">"), text.rfind(_CLOSE)
    if not text.startswith(_OPEN) or start < 0 or end < start:
        return None
    try:
        d = json.loads(text[start + 1:end])
        return ToolResult(tool=tool, ok=bool(d["ok"]), empty=bool(d["empty"]), for_llm=dict(d["data"]),
                          suggest_periods=list(d.get("suggest_periods", [])),
                          chart_paths=["chart"] * int(d.get("charts_created", 0)))
    except (ValueError, KeyError, TypeError):
        return None


# --- the "data_summary" field of the result ------------------------------------------------
_HEADLINE_KEYS = {
    "plot_category_breakdown": ("period_label", "total_spend", "top_category"),
    "plot_monthly_spending_trend": ("period_label", "average_monthly_spend", "highest_month", "lowest_month"),
    "plot_income_vs_expense": ("period_label", "total_income", "total_expenses", "net_savings", "savings_rate_pct"),
    "plot_top_subcategories": ("period_label", "parent_category", "category_total"),
    "query_transactions": ("period_label", "category", "group_by", "agg", "rows"),
    "get_financial_summary": ("period_label", "income", "spend", "net", "savings_rate_pct", "top_category"),
    "get_period_availability": ("category", "months_with_spending"),
}


def headline(r: ToolResult) -> dict:
    """The few figures that identify what a tool found; this is what lands in `data_summary`."""
    if not r.ok:
        return {"tool": r.tool, "error": r.error_code}
    if r.empty:
        return {"tool": r.tool, "empty": True, "periods_with_data": list(r.suggest_periods)}
    keys = _HEADLINE_KEYS.get(r.tool, ())
    return {"tool": r.tool, **{k: r.for_llm[k] for k in keys if k in r.for_llm}}
