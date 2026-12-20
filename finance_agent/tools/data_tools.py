"""Data tools: numbers for the answer without a chart. All run on ctx.df (one user's rows)."""

from __future__ import annotations

from .. import ops
from ..contracts import ToolResult
from ..periods import resolve_period
from ._common import clean_label, no_data, period_range
from .context import ToolContext
from .schemas import AvailabilityArgs, QueryArgs, SummaryArgs


def query_transactions(args: QueryArgs, ctx: ToolContext) -> ToolResult:
    rng = period_range(ctx, args.period, args.start_month, args.end_month)
    rows = ops.aggregate(
        ctx.df, rng=rng, category=args.category, by=args.group_by, agg=args.agg,
        sort=args.sort, descending=args.descending, top_n=args.top_n,
    )
    if not rows:
        return no_data("query_transactions", ctx, rng, args.category, ops.periods_with_data(ctx.df, args.category))
    return ToolResult(
        tool="query_transactions",
        for_llm={
            "period": rng.label,
            "period_label": rng.pretty,
            "category": args.category or "ALL",
            "group_by": args.group_by,
            "agg": args.agg,
            "rows": [{"key": clean_label(r.key), "value": r.value, "count": r.count} for r in rows],
        },
    )


def get_period_availability(args: AvailabilityArgs, ctx: ToolContext) -> ToolResult:
    months = ops.periods_with_data(ctx.df, args.category)
    if not months:
        return no_data("get_period_availability", ctx, None, args.category, [])
    return ToolResult(
        tool="get_period_availability",
        for_llm={
            "category": args.category or "ALL",
            "months_with_spending": months,
            "data_range": list(ctx.data_bounds),
        },
    )


def get_financial_summary(args: SummaryArgs, ctx: ToolContext) -> ToolResult:
    lo, hi = ctx.data_bounds
    rng = resolve_period(args.period, ctx.today, lo, hi)
    s = ops.summary(ctx.df, rng)
    if s["transaction_count"] == 0:
        return no_data("get_financial_summary", ctx, rng, None, ops.periods_with_data(ctx.df))
    return ToolResult(tool="get_financial_summary", for_llm={**s, "period_label": rng.pretty})
