"""Run the input guardrails; a block sends the request to the refusal node."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict

from ..guardrails.input_guard import InputGuard
from ..state import RunState


def make_input_guard(guard: InputGuard) -> Callable[[RunState], dict]:
    def input_guard(s: RunState) -> dict:
        decision = guard.check(s["prompt"], s["user_id"])
        v = decision.verdict
        return {
            "blocked": v.blocked,
            "refusal": v.refusal_text,
            "clean_prompt": decision.prompt,
            "flags": list(v.flags),
            "signals": [asdict(sig) for sig in decision.signals],
            "stage_ms": dict(decision.stage_ms),
        }

    return input_guard
