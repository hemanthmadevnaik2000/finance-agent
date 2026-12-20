"""Repair ladder for an answer the output guard rejected.

First failure with a working LLM: tell it which figures were not in the tool results and let it try once more.
Otherwise (second failure, or the guard asked for it directly): write the answer from the tool results with the
deterministic narrator, which is grounded by construction.
"""

from __future__ import annotations

from collections.abc import Callable

from langchain_core.messages import HumanMessage

from ..contracts import Flag
from ..narrate import compose
from ..llm.prompts import ungrounded_figures_message
from ..state import RunState


def make_repair() -> Callable[[RunState], dict]:
    def repair(s: RunState) -> dict:
        can_retry = (
            s.get("output_action") == "repair"
            and s.get("repair_attempts", 0) < 1
            and s.get("steps", 0) > 0  # an LLM actually wrote this draft
            and Flag.FALLBACK_ROUTER.value not in s.get("flags", [])
        )
        if can_retry:
            return {"messages": [HumanMessage(ungrounded_figures_message(s.get("offending", [])))],
                    "repair_attempts": s.get("repair_attempts", 0) + 1, "next_step": "agent"}
        text = compose(s.get("tool_results", []), charts=len(s.get("charts", [])))
        return {"final_text": text, "flags": [Flag.TEMPLATE_USED.value], "next_step": "finalize"}

    return repair
