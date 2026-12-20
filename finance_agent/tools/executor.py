"""Run a batch of tool calls for one request: de-duplicate, cap, collect charts and flags.

Used by the graph's tools node (calls chosen by the LLM) and by the keyword-router fallback
(calls chosen by rules), so both paths go through exactly the same validation and limits.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from ..contracts import Flag, ToolResult
from .context import ToolContext
from .registry import run_tool

MAX_CALLS_PER_STEP = 6


@dataclass
class Executed:
    """One outcome per input call, in order. `duplicate_of` is set when the call was skipped."""

    call_id: str
    name: str
    result: ToolResult
    duplicate_of: str | None = None
    args: dict = field(default_factory=dict)  # the arguments as the model sent them (parsed), for history


@dataclass
class Batch:
    items: list[Executed] = field(default_factory=list)
    charts: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)

    @property
    def results(self) -> list[ToolResult]:
        return [i.result for i in self.items if i.duplicate_of is None]

    @property
    def ops(self) -> list[str]:
        """Readable operation strings for the query history, e.g. `plot_category_breakdown(period=last_month)`."""
        return [describe(i.name, i.args) for i in self.items if i.duplicate_of is None and i.result.ok]

    @property
    def chart_calls(self) -> list[dict]:
        return [{"tool": i.name, "args": i.args} for i in self.items
                if i.duplicate_of is None and i.result.ok and i.result.chart_paths]


def make_context(user_id: str, df: pd.DataFrame, today: date, output_dir: Path | str, data_version: str) -> ToolContext:
    return ToolContext(user_id, df, today, Path(output_dir), data_version)


def _parse_args(raw: Any) -> dict:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else {}
        except ValueError:
            return {}
    return {str(k): v for k, v in raw.items() if k != "user_id"} if isinstance(raw, dict) else {}


def describe(name: str, args: Mapping[str, Any]) -> str:
    return f"{name}(" + ", ".join(f"{k}={v}" for k, v in sorted(args.items())) + ")"


def _key(name: str, args: Any) -> str:
    return name + json.dumps(args, sort_keys=True, default=str)


def execute(
    calls: Iterable[Mapping[str, Any]],
    ctx: ToolContext,
    *,
    chart_budget: int,
    charts_so_far: int = 0,
) -> Batch:
    """`calls`: mappings with `name`, `args` (dict or JSON string) and `id`. Never raises."""
    batch = Batch()
    seen: dict[str, str] = {}
    for n, call in enumerate(calls):
        name, args, cid = call.get("name", ""), call.get("args") or {}, str(call.get("id") or f"call_{n}")
        if n >= MAX_CALLS_PER_STEP:
            res = ToolResult.error(str(name), "too_many_calls")
            batch.items.append(Executed(cid, str(name), res, args=_parse_args(args)))
            batch.flags.append(Flag.TOOL_ERROR.value)
            continue
        k = _key(str(name), args)
        if k in seen:
            first = next(i for i in batch.items if i.call_id == seen[k])
            batch.items.append(Executed(cid, str(name), first.result, duplicate_of=seen[k], args=first.args))
            continue
        seen[k] = cid
        res = run_tool(str(name), args, ctx)
        batch.flags.extend(res.flags)
        if not res.ok:
            batch.flags.append(Flag.TOOL_ERROR.value)
        if res.chart_paths:
            room = max(0, chart_budget - charts_so_far - len(batch.charts))
            kept = res.chart_paths[:room]
            batch.charts.extend(kept)
            if len(kept) < len(res.chart_paths):
                res.chart_paths = kept
        batch.items.append(Executed(cid, str(name), res, args=_parse_args(args)))
    return batch
