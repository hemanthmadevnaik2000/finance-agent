"""Assemble what the model sees: rules + this user's profile aggregates + a trimmed history, then the question."""

from __future__ import annotations

from collections.abc import Callable

from langchain_core.messages import HumanMessage, SystemMessage

from ..contracts import Flag, HistoryEntry
from ..guardrails.operational.budget import CHARS_PER_TOKEN, fit_history
from ..llm.prompts import system_prompt, wrap_question
from ..memory import UserMemory
from ..state import RunState


def _size(h: HistoryEntry) -> int:
    return len(h.prompt) + len(h.operation) + len(h.result_summary) + 24


def make_build_context(memory: UserMemory, today: str, max_input_tokens: int, canary: str = "") -> Callable[[RunState], dict]:
    def build_context(s: RunState) -> dict:
        ctx = s["user_ctx"]
        question = wrap_question(s["clean_prompt"])
        viz = memory.get_viz(ctx.user_id)
        base = system_prompt(ctx.profile, today, viz, (), canary)
        room = max_input_tokens * CHARS_PER_TOKEN - len(base) - len(question)
        kept, trimmed = fit_history(memory.recent_history(ctx.user_id), _size, max_chars=max(0, room))
        system = base if not kept else system_prompt(ctx.profile, today, viz, kept, canary)
        return {
            "messages": [SystemMessage(system), HumanMessage(question)],
            "flags": [Flag.TOKEN_BUDGET_TRIMMED.value] if trimmed else [],
        }

    return build_context
