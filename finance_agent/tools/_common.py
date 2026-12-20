"""Helpers shared by the data tools and the chart tools."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

from ..charts import CHART_VERSION
from ..contracts import ToolResult
from ..periods import MonthRange, explicit, resolve_period
from ..textutil import clean_text
from .context import ToolContext


def clean_label(value: object, limit: int = 60) -> str:
    """Make a dataset string safe to show the model as data (merchant names are untrusted)."""
    return clean_text(value, limit)


def period_range(
    ctx: ToolContext, period: str | None, start: str | None = None, end: str | None = None
) -> MonthRange:
    lo, hi = ctx.data_bounds
    if start:
        return explicit(start, end)
    return resolve_period(period or "all", ctx.today, lo, hi)


def no_data(tool: str, ctx: ToolContext, rng: MonthRange | None, category: str | None, suggestions: list[str]) -> ToolResult:
    """Empty result that carries what the model needs to explain it and suggest a period."""
    res = ToolResult.no_data(tool, suggestions)
    res.for_llm.update({
        "requested_period": rng.label if rng else None,
        "requested_category": category or "ALL",
        "data_range": list(ctx.data_bounds),
    })
    return res


def chart_path(ctx: ToolContext, short_name: str, payload: dict) -> Path:
    """`<output>/<user_id>_<chart>_<hash>.png`. Never contains a name or merchant."""
    key = {"chart": short_name, "style": CHART_VERSION, "data": ctx.data_version, **payload}
    digest = hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:8]
    return Path(ctx.output_dir) / f"{ctx.user_id}_{short_name}_{digest}.png"


def render_or_reuse(path: Path, ctx: ToolContext, render: Callable[[Path], None]) -> None:
    """Same user, same arguments, same data version -> reuse the existing file."""
    if ctx.data_version and path.is_file():
        return
    render(path)
