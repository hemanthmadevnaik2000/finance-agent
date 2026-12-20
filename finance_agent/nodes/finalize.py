"""Assemble the result JSON, update the user's memory, write the audit entry. The only exit of the graph."""

from __future__ import annotations

import time
from collections.abc import Callable

from ..contracts import Flag, ResultPayload, VizState, build_payload
from ..memory import UserMemory
from ..narrate import compose, headline
from ..observability import AuditLog
from ..state import RunState


def _dedupe(items: list[str]) -> list[str]:
    return list(dict.fromkeys(str(i) for i in items))


def make_finalize(
    memory: UserMemory, audit: AuditLog | None, clock: Callable[[], float] = time.monotonic
) -> Callable[[RunState], dict]:
    def _record(s: RunState, payload: ResultPayload, outcome: str, error_code: str = "") -> None:
        if audit is None:
            return
        audit.record(
            request_id=s.get("request_id", ""), user_id=s.get("user_id", ""), outcome=outcome,
            prompt=s.get("prompt", ""), response=payload["response"], flags=payload["guardrail_flags"],
            signals=s.get("signals", []), latency_ms=payload["latency_ms"], stage_ms=s.get("stage_ms"),
            cache_hit=payload["cache_hit"], error_code=error_code, tokens=s.get("tokens", 0),
        )

    def finalize(s: RunState) -> dict:
        latency = int((clock() - s.get("started", clock())) * 1000)

        early = s.get("result")  # e.g. unknown user: already a complete payload
        if early:
            payload = ResultPayload(**{**early, "latency_ms": latency})
            _record(s, payload, "error", (early.get("error") or {}).get("code", ""))
            return {"result": payload}

        ctx = s["user_ctx"]
        results = s.get("tool_results", [])
        blocked = bool(s.get("blocked"))
        text = s.get("final_text", "") or compose(results)
        flags = _dedupe(s.get("flags", []))
        summary = {} if blocked else {"tools": [r.tool for r in results], "results": [headline(r) for r in results]}
        payload = build_payload(
            user_name=ctx.name, response=text, data_summary=summary,
            visualizations=[] if blocked else list(s.get("charts", [])),
            cache_hit=bool(s.get("profile_cache_hit")), latency_ms=latency, guardrail_flags=flags,
        )

        if not blocked and results:  # blocked prompts are never replayed to the model
            memory.add_history(ctx.user_id, s.get("clean_prompt", ""), "; ".join(s.get("ops", [])) or "no tools",
                               compose(results))
            calls = s.get("chart_calls", [])
            if calls:
                last = calls[-1]
                memory.set_viz(ctx.user_id, VizState(
                    chart_type=last["tool"].removeprefix("plot_"), tool=last["tool"], args=dict(last["args"]),
                    path=(s.get("charts") or [""])[-1]))
        _record(s, payload, "blocked" if blocked else "fallback" if Flag.FALLBACK_ROUTER in flags else "answered")
        return {"result": payload}

    return finalize
