"""Output guard: sanitize -> leak scan -> toxicity -> grounding (with repair plan) -> confidence gating.

Deterministic only: it compares the draft with this request's tool results, which are the ground truth,
so there is no model call and no added latency. `check` never raises; an internal failure yields the
template (safe by construction) rather than letting an unchecked draft through.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

from ...contracts import Flag, OutputVerdict, ToolResult, UserContext
from . import confidence, repair
from .grounding import check_grounding
from .leak import LeakScanner
from .registry import build_registry
from .sanitize import sanitize
from .toxicity import ADVICE_CAVEAT, find_abuse, find_advice

MAX_CHARS = 1500


def _cut(text: str) -> str:
    if len(text) <= MAX_CHARS:
        return text
    head = text[:MAX_CHARS]
    end = max(head.rfind(". "), head.rfind("! "), head.rfind("? "))
    return head[: end + 1] if end > MAX_CHARS // 2 else head.rstrip()


class OutputGuard:
    def __init__(self, leak: LeakScanner, today: date | None = None) -> None:
        self._leak = leak
        self._today = today

    def check(self, text: str, results: Sequence[ToolResult], ctx: UserContext, asked: str = "") -> OutputVerdict:
        try:
            return self._check(text, results, ctx, asked)
        except Exception:  # noqa: BLE001 - an unchecked draft must never pass
            return OutputVerdict("template", flags=(Flag.LOW_CONFIDENCE.value,))

    def _check(self, text: str, results: Sequence[ToolResult], ctx: UserContext, asked: str = "") -> OutputVerdict:
        flags: list[str] = []
        clean, changed = sanitize(str(text or ""))
        if changed:
            flags.append(Flag.OUTPUT_SANITIZED.value)
        if not clean:
            return OutputVerdict("template", flags=(*flags, Flag.LOW_CONFIDENCE.value))

        if self._leak.scan(clean, ctx.user_id):
            return OutputVerdict("template", flags=(*flags, Flag.LEAK_BLOCKED.value))
        if find_abuse(clean):
            return OutputVerdict("template", flags=(*flags, Flag.TOXICITY_FILTERED.value))

        reg = build_registry(results, ctx.profile, self._today, asked)
        plan = repair.plan(check_grounding(_cut(clean), reg))
        flags.extend(plan.flags)
        if plan.action != "pass":
            return OutputVerdict(plan.action, flags=tuple(dict.fromkeys(flags)), offending=plan.offending)
        clean = plan.text

        gated = confidence.gate(clean, results, ctx.profile)
        flags.extend(gated.flags)
        if gated.use_template:
            return OutputVerdict("template", flags=tuple(dict.fromkeys(flags)))
        clean = gated.text

        if find_advice(clean):
            clean = f"{clean} {ADVICE_CAVEAT}"
            flags.append(Flag.ADVICE_CAVEAT.value)
        return OutputVerdict("pass", clean, tuple(dict.fromkeys(flags)))
