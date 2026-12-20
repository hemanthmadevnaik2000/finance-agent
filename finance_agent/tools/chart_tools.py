"""The four required chart tools. Each computes with `ops`, renders with `charts`, and
returns small stats for the model (it never sees the image)."""

from __future__ import annotations

from pathlib import Path

from .. import charts, ops
from ..contracts import ToolResult
from ..periods import is_partial, lookback
from ._common import chart_path, no_data, period_range, render_or_reuse
from .context import ToolContext
from .schemas import BreakdownArgs, IncomeExpenseArgs, SubcategoriesArgs, TrendArgs


def _share(value: float, total: float) -> float | None:
    return round(100 * value / total, 1) if total else None


def plot_monthly_spending_trend(args: TrendArgs, ctx: ToolContext) -> ToolResult:
    tool = "plot_monthly_spending_trend"
    rng = lookback(args.months, ctx.today)
    series = ops.monthly_spend(ctx.df, rng, args.category_filter)
    if not any(p.value for p in series):
        return no_data(tool, ctx, rng, args.category_filter, ops.periods_with_data(ctx.df, args.category_filter))
    rolling = ops.rolling_average(ctx.df, rng, 3, args.category_filter)
    partial = is_partial(rng.end, ctx.today)

    path = chart_path(ctx, "trend", {"range": [rng.start, rng.end], "category": args.category_filter})
    label = charts.pretty_name(args.category_filter) if args.category_filter else None
    render_or_reuse(path, ctx, lambda p: charts.render_trend(
        p, series, rolling,
        title="Monthly spending" + (f" · {label}" if label else ""),
        subtitle=rng.pretty, partial_last=partial))

    values = [p.value for p in series]
    hi, lo = max(series, key=lambda p: p.value), min(series, key=lambda p: p.value)
    prev, last = (values[-2], values[-1]) if len(values) > 1 else (0, values[-1])
    return ToolResult(
        tool=tool,
        chart_paths=[Path(path).as_posix()],
        for_llm={
            "chart": "monthly spending line with 3-month rolling average",
            "period_label": rng.pretty,
            "category": args.category_filter or "ALL",
            "months": [
                {"month": p.month, "spend": p.value, "rolling_avg_3m": r}
                for p, r in zip(series, rolling)
            ],
            "average_monthly_spend": round(sum(values) / len(values), 2),
            "highest_month": {"month": hi.month, "spend": hi.value},
            "lowest_month": {"month": lo.month, "spend": lo.value},
            "last_vs_previous_change_pct": round(100 * (last - prev) / prev, 1) if prev > 0 else None,
            "month_in_progress": rng.end if partial else None,
        },
    )


def plot_category_breakdown(args: BreakdownArgs, ctx: ToolContext) -> ToolResult:
    tool = "plot_category_breakdown"
    rng = period_range(ctx, args.period)
    items, total = ops.category_breakdown(ctx.df, rng, args.top_n)
    if not items:
        return no_data(tool, ctx, rng, None, ops.periods_with_data(ctx.df))

    path = chart_path(ctx, "category_breakdown", {"range": [rng.start, rng.end], "top_n": args.top_n})
    render_or_reuse(path, ctx, lambda p: charts.render_donut(
        p, items, total, title="Spending by category", subtitle=rng.pretty))

    return ToolResult(
        tool=tool,
        chart_paths=[Path(path).as_posix()],
        for_llm={
            "chart": "donut of spending by parent category",
            "period_label": rng.pretty,
            "total_spend": total,
            "top_category": items[0].key,
            "categories": [
                {"category": g.key, "amount": g.value, "share_pct": _share(g.value, total)} for g in items
            ],
        },
    )


def plot_income_vs_expense(args: IncomeExpenseArgs, ctx: ToolContext) -> ToolResult:
    tool = "plot_income_vs_expense"
    rng = lookback(args.months, ctx.today)
    rows = ops.income_vs_expense(ctx.df, rng)
    if not any(r.income or r.expense for r in rows):
        return no_data(tool, ctx, rng, None, ops.periods_with_data(ctx.df))
    partial = is_partial(rng.end, ctx.today)

    path = chart_path(ctx, "income_vs_expense", {"range": [rng.start, rng.end], "net": args.show_net_line})
    render_or_reuse(path, ctx, lambda p: charts.render_income_expense(
        p, rows, show_net=args.show_net_line, title="Income vs expenses", subtitle=rng.pretty,
        partial_last=partial))

    income, expense = sum(r.income for r in rows), sum(r.expense for r in rows)
    net = income - expense
    return ToolResult(
        tool=tool,
        chart_paths=[Path(path).as_posix()],
        for_llm={
            "chart": "grouped income and expense bars" + (" with net savings line" if args.show_net_line else ""),
            "period_label": rng.pretty,
            "months": [
                {"month": r.month, "income": r.income, "expense": r.expense, "net": r.net} for r in rows
            ],
            "total_income": income,
            "total_expenses": expense,
            "net_savings": net,
            "savings_rate_pct": round(100 * net / income, 1) if income > 0 else None,
            "months_with_deficit": [r.month for r in rows if r.net < 0],
            "month_in_progress": rng.end if partial else None,
        },
    )


def plot_top_subcategories(args: SubcategoriesArgs, ctx: ToolContext) -> ToolResult:
    tool = "plot_top_subcategories"
    rng = period_range(ctx, args.period)
    items = ops.top_subcategories(ctx.df, args.parent_category, rng, args.top_n)
    if not items:
        return no_data(tool, ctx, rng, args.parent_category, ops.periods_with_data(ctx.df, args.parent_category))

    (whole,) = ops.aggregate(ctx.df, rng=rng, category=args.parent_category, by="none")
    path = chart_path(ctx, "top_subcategories", {
        "range": [rng.start, rng.end], "parent": args.parent_category, "top_n": args.top_n})
    render_or_reuse(path, ctx, lambda p: charts.render_top_bars(
        p, items, title=f"{charts.pretty_name(args.parent_category)} spending by type", subtitle=rng.pretty))

    return ToolResult(
        tool=tool,
        chart_paths=[Path(path).as_posix()],
        for_llm={
            "chart": "horizontal bars of subcategories",
            "parent_category": args.parent_category,
            "period_label": rng.pretty,
            "category_total": whole.value,
            "subcategories": [
                {"subcategory": g.key, "amount": g.value, "transactions": g.count,
                 "share_pct": _share(g.value, whole.value)} for g in items
            ],
        },
    )
