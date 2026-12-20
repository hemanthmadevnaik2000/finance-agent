"""Fixed, validated operations on ONE user's cleaned frame.

No exec, no eval, no generated code: every operation is an explicit function with
typed arguments. Each public function first checks that the frame holds a single
user (defense in depth for the spec rule that the operation layer must never see
another user's rows).

Money conventions: spend = rows whose parent category is not INCOME (amounts are
positive); income = INCOME rows with the sign flipped to positive.
"""

from __future__ import annotations

from typing import Literal

import pandas as pd

from .contracts import GroupValue, IncomeExpenseRow, MonthValue
from .errors import IsolationViolation
from .periods import MonthRange

INCOME = "INCOME"
AMOUNT = "transaction_amount"
OTHER = "Other"

GroupBy = Literal["category", "subcategory", "merchant", "month", "none"]
Agg = Literal["sum", "count", "mean"]
_GROUP_COLUMN = {
    "category": "parent_category",
    "subcategory": "sub_category",
    "merchant": "merchant_name",
    "month": "month",
}


# --- guards and row selection ---------------------------------------------
def require_single_user(df: pd.DataFrame) -> None:
    if df["user_id"].nunique() > 1:
        raise IsolationViolation("frame contains more than one user")


def _spend(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["parent_category"] != INCOME]


def _income(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["parent_category"] == INCOME]


def in_range(df: pd.DataFrame, rng: MonthRange) -> pd.DataFrame:
    return df[(df["month"] >= rng.start) & (df["month"] <= rng.end)]


def _by_month(rows: pd.DataFrame, sign: int) -> dict[str, int]:
    return {str(m): sign * int(v) for m, v in rows.groupby("month")[AMOUNT].sum().items()}


# --- series ----------------------------------------------------------------
def monthly_spend(df: pd.DataFrame, rng: MonthRange, category: str | None = None) -> list[MonthValue]:
    """Spend per month across `rng`, zero-filled for months without transactions."""
    require_single_user(df)
    rows = _spend(df)
    if category:
        rows = rows[rows["parent_category"] == category]
    totals = _by_month(rows, 1)
    return [MonthValue(m, totals.get(m, 0)) for m in rng.months()]


def rolling_average(
    df: pd.DataFrame, rng: MonthRange, window: int = 3, category: str | None = None
) -> list[float | None]:
    """Trailing `window`-month average of spend, aligned with `rng.months()`.

    History before the visible window is used, so the first visible points are real
    averages. A value is None until `window` months of the user's data exist.
    """
    require_single_user(df)
    months = rng.months()
    if df.empty:
        return [None] * len(months)
    first = str(df["month"].min())
    if first > rng.end:
        return [None] * len(months)
    history = monthly_spend(df, MonthRange(first, rng.end), category)  # never before the data
    values = [p.value for p in history]
    out: dict[str, float | None] = {}
    for i, p in enumerate(history):
        out[p.month] = round(sum(values[i - window + 1 : i + 1]) / window, 2) if i + 1 >= window else None
    return [out.get(m) for m in months]  # months before the data start map to None


def income_vs_expense(df: pd.DataFrame, rng: MonthRange) -> list[IncomeExpenseRow]:
    require_single_user(df)
    income = _by_month(_income(df), -1)
    expense = _by_month(_spend(df), 1)
    rows = []
    for m in rng.months():
        i, e = income.get(m, 0), expense.get(m, 0)
        rows.append(IncomeExpenseRow(m, i, e, i - e))
    return rows


# --- grouping --------------------------------------------------------------
def aggregate(
    df: pd.DataFrame,
    *,
    rng: MonthRange | None = None,
    category: str | None = None,
    by: GroupBy = "none",
    agg: Agg = "sum",
    sort: Literal["value", "key"] = "value",
    descending: bool = True,
    top_n: int | None = None,
) -> list[GroupValue]:
    """Group spend rows and aggregate; the single general query primitive."""
    require_single_user(df)
    rows = _spend(df)
    if rng is not None:
        rows = in_range(rows, rng)
    if category:
        rows = rows[rows["parent_category"] == category]
    if rows.empty:
        return []

    def reduce(s: pd.Series) -> float:
        if agg == "count":
            return int(len(s))
        if agg == "mean":
            return round(float(s.mean()), 2)
        return int(s.sum())

    if by == "none":
        return [GroupValue("total", reduce(rows[AMOUNT]), int(len(rows)))]

    col = _GROUP_COLUMN[by]
    items = [
        GroupValue(str(k), reduce(g[AMOUNT]), int(len(g))) for k, g in rows.groupby(col, sort=False)
    ]
    if sort == "key":
        items.sort(key=lambda x: x.key, reverse=descending)
    else:
        items.sort(key=lambda x: (-x.value if descending else x.value, x.key))
    return items[:top_n] if top_n else items


def category_breakdown(
    df: pd.DataFrame, rng: MonthRange, top_n: int = 7
) -> tuple[list[GroupValue], int]:
    """Spend by parent category (top_n, the rest grouped as Other) and the total spend."""
    require_single_user(df)
    items = [g for g in aggregate(df, rng=rng, by="category") if g.value > 0]
    total = int(_spend(in_range(df, rng))[AMOUNT].sum())
    if len(items) > top_n:
        rest = items[top_n:]
        items = items[:top_n] + [
            GroupValue(OTHER, sum(g.value for g in rest), sum(g.count for g in rest))
        ]
    return items, total


def top_subcategories(
    df: pd.DataFrame, parent_category: str, rng: MonthRange, top_n: int = 5
) -> list[GroupValue]:
    return aggregate(df, rng=rng, category=parent_category, by="subcategory", top_n=top_n)


# --- availability and summaries -------------------------------------------
def periods_with_data(df: pd.DataFrame, category: str | None = None) -> list[str]:
    """Months in which the user has spend (optionally within one parent category)."""
    require_single_user(df)
    rows = _spend(df)
    if category:
        rows = rows[rows["parent_category"] == category]
    return sorted(str(m) for m in rows["month"].unique())


def summary(df: pd.DataFrame, rng: MonthRange) -> dict:
    """Income, spend, net, savings rate and top category over a range."""
    require_single_user(df)
    window = in_range(df, rng)
    income = -int(_income(window)[AMOUNT].sum())
    spend = int(_spend(window)[AMOUNT].sum())
    top = [g for g in aggregate(df, rng=rng, by="category") if g.value > 0][:1]
    return {
        "period": rng.label,
        "income": income,
        "spend": spend,
        "net": income - spend,
        "savings_rate_pct": round(100 * (income - spend) / income, 1) if income > 0 else None,
        "top_category": top[0].key if top else None,
        "transaction_count": int(len(window)),
    }
