"""When the LLM is unusable (down, timed out, malformed twice, out of steps): answer without it.

Uses whatever tool results already exist; if there are none, the keyword router picks the tools and they
run through the same validated executor. The text is written by the deterministic narrator.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path

from ..contracts import Flag
from ..llm.router import route
from ..narrate import HELP_TEXT, compose
from ..state import RunState
from ..tools import execute, make_context


def make_fallback_router(output_dir: Path, today: date, data_version: str, max_charts: int) -> Callable[[RunState], dict]:
    def fallback_router(s: RunState) -> dict:
        out: dict = {"flags": [Flag.FALLBACK_ROUTER.value], "final_text": ""}
        results = list(s.get("tool_results", []))
        charts = len(s.get("charts", []))
        if not results:
            ctx_user = s["user_ctx"]
            top = ctx_user.profile.top_categories[0][0] if ctx_user.profile.top_categories else None
            plan = route(s["clean_prompt"], today.isoformat(), top)
            if not plan.calls:
                out["final_text"] = HELP_TEXT
                return out
            ctx = make_context(ctx_user.user_id, ctx_user.df, today, output_dir, data_version)
            calls = [{"name": c.name, "args": c.args, "id": f"fb_{n}"} for n, c in enumerate(plan.calls)]
            batch = execute(calls, ctx, chart_budget=max_charts, charts_so_far=charts)
            results = batch.results
            charts += len(batch.charts)
            out.update(tool_results=batch.results, charts=batch.charts, ops=batch.ops,
                       chart_calls=batch.chart_calls)
            out["flags"] += batch.flags
        out["final_text"] = compose(results, charts=charts)
        return out

    return fallback_router
