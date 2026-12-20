"""Execute the tool calls the model asked for. Our own node (not a prebuilt one) so that user_id comes
from the request, arguments are validated, calls are de-duplicated and capped, and results are wrapped as data."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path

from langchain_core.messages import ToolMessage

from ..narrate import encode_tool_result
from ..state import RunState
from ..tools import execute, make_context


def make_tools_node(output_dir: Path, today: date, data_version: str, max_charts: int) -> Callable[[RunState], dict]:
    def tools(s: RunState) -> dict:
        ctx_user = s["user_ctx"]
        calls = [{"name": c["name"], "args": c["args"], "id": c["id"]} for c in s["messages"][-1].tool_calls]
        ctx = make_context(ctx_user.user_id, ctx_user.df, today, output_dir, data_version)
        batch = execute(calls, ctx, chart_budget=max_charts, charts_so_far=len(s.get("charts", [])))
        return {
            "messages": [ToolMessage(content=encode_tool_result(i.result), tool_call_id=i.call_id, name=i.name)
                         for i in batch.items],
            "tool_results": batch.results,
            "charts": batch.charts,
            "flags": batch.flags,
            "ops": batch.ops,
            "chart_calls": batch.chart_calls,
        }

    return tools
