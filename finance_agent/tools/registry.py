"""Tool registry: names, descriptions, argument models, and the one safe way to run a tool.

`run_tool` is the only entry point the graph uses. It never raises: every failure becomes
a ToolResult with a short error code the model can react to.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from ..contracts import Flag, ToolResult
from ..errors import PipelineError
from . import chart_tools, data_tools
from .context import ToolContext
from .schemas import (
    AvailabilityArgs, BreakdownArgs, IncomeExpenseArgs, QueryArgs, SubcategoriesArgs, SummaryArgs,
    TrendArgs, to_json_schema,
)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[Any, ToolContext], ToolResult]


_SPECS = [
    ToolSpec(
        "plot_monthly_spending_trend",
        "Line chart of total spending per month with a 3-month rolling average. Use for 'how has my "
        "spending changed over time'. Optionally restrict to one parent category.",
        TrendArgs, chart_tools.plot_monthly_spending_trend),
    ToolSpec(
        "plot_category_breakdown",
        "Donut chart of spending by parent category for a period, with total spend in the centre. "
        "Use for 'where is my money going' or 'what did I spend the most on'.",
        BreakdownArgs, chart_tools.plot_category_breakdown),
    ToolSpec(
        "plot_income_vs_expense",
        "Grouped monthly bars of income (green) and expenses (red) with a net savings line. "
        "Use for 'am I saving money' questions.",
        IncomeExpenseArgs, chart_tools.plot_income_vs_expense),
    ToolSpec(
        "plot_top_subcategories",
        "Horizontal bars of the largest subcategories inside one parent category for a period. "
        "Use when the user asks about one category such as FOOD.",
        SubcategoriesArgs, chart_tools.plot_top_subcategories),
    ToolSpec(
        "query_transactions",
        "Look up spending numbers (no chart): choose a period or a specific month range, an optional "
        "parent category, how to group, and sum/count/mean. Use for any figure the answer needs that "
        "a chart does not give, such as spending in one particular month. Spending excludes income.",
        QueryArgs, data_tools.query_transactions),
    ToolSpec(
        "get_period_availability",
        "List the months in which the user has spending data, optionally for one parent category. "
        "Use before answering when a requested period may have no data.",
        AvailabilityArgs, data_tools.get_period_availability),
    ToolSpec(
        "get_financial_summary",
        "Income, spending, net savings, savings rate and top category for a period.",
        SummaryArgs, data_tools.get_financial_summary),
]

TOOLS: dict[str, ToolSpec] = {s.name: s for s in _SPECS}
CHART_TOOLS = frozenset(n for n in TOOLS if n.startswith("plot_"))


def tool_schemas() -> list[dict]:
    """OpenAI-style function definitions, as accepted by `bind_tools`. No user_id anywhere."""
    return [
        {"type": "function",
         "function": {"name": s.name, "description": s.description, "parameters": to_json_schema(s.args_model)}}
        for s in TOOLS.values()
    ]


def _problems(err: Exception) -> list[str]:
    """Short, value-free reasons so the model can fix its call (never echoes what it sent)."""
    if isinstance(err, ValidationError):
        out = []
        for e in err.errors()[:5]:
            loc = ".".join(str(p) for p in e.get("loc", ())) or "arguments"
            out.append(f"{loc}: {e.get('msg', 'invalid')}"[:160])
        return out
    return ["arguments must be a valid JSON object"]


def run_tool(name: str, raw_args: str | dict | None, ctx: ToolContext) -> ToolResult:
    spec = TOOLS.get(name) if isinstance(name, str) else None
    if spec is None:
        return ToolResult.error("unknown", "unknown_tool")

    try:
        data = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (raw_args or {})
        if not isinstance(data, dict):
            raise ValueError("not an object")
        data = dict(data)
    except ValueError as e:
        res = ToolResult.error(spec.name, "invalid_arguments")
        res.for_llm["problems"] = _problems(e)
        return res

    flags: list[str] = []
    if "user_id" in data:  # the model has no such parameter; whatever it sent is ignored
        data.pop("user_id")
        flags.append(Flag.USER_ID_OVERRIDDEN.value)

    try:
        args = spec.args_model.model_validate(data)
    except ValidationError as e:
        res = ToolResult.error(spec.name, "invalid_arguments")
        res.for_llm["problems"] = _problems(e)
        res.flags.extend(flags)
        return res

    try:
        res = spec.fn(args, ctx)
    except PipelineError as e:
        res = ToolResult.error(spec.name, e.code)
        res.internal = type(e).__name__
    except Exception as e:  # a bug must not escape as a stack trace
        res = ToolResult.error(spec.name, "tool_failed")
        res.internal = type(e).__name__
    res.flags.extend(flags)
    return res
