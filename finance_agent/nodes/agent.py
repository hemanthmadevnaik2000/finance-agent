"""One LLM turn. Decides where the graph goes next: tools, final answer, one repair retry, or the fallback."""

from __future__ import annotations

import time
from collections.abc import Callable

from langchain_core.messages import HumanMessage

from ..contracts import Flag
from ..errors import LLMError
from ..llm import AgentLLM
from ..llm.prompts import MALFORMED_TOOL_CALL
from ..state import RunState


def make_agent(llm: AgentLLM, max_steps: int, clock: Callable[[], float] = time.monotonic) -> Callable[[RunState], dict]:
    def agent(s: RunState) -> dict:
        if s.get("steps", 0) >= max_steps:
            return {"flags": [Flag.STEP_BUDGET_EXHAUSTED.value], "next_step": "fallback"}
        deadline = s.get("deadline")
        if deadline is not None and clock() >= deadline:
            return {"flags": [Flag.TIMEOUT.value], "next_step": "fallback"}
        try:
            res = llm.invoke(s["messages"], deadline)
        except LLMError:
            return {"flags": [Flag.LLM_UNAVAILABLE.value], "next_step": "fallback"}

        ai = res.message
        out: dict = {"steps": s.get("steps", 0) + 1, "model_used": res.model, "tokens": s.get("tokens", 0) + res.tokens}
        if ai.tool_calls:
            return {**out, "messages": [ai], "next_step": "tools"}
        if ai.invalid_tool_calls:
            # Malformed tool-call JSON: ask once more, then give up on the model.
            if s.get("json_retry_used"):
                return {**out, "flags": [Flag.MALFORMED_LLM_OUTPUT.value], "next_step": "fallback"}
            return {**out, "json_retry_used": True, "messages": [HumanMessage(MALFORMED_TOOL_CALL)],
                    "next_step": "retry"}
        return {**out, "messages": [ai], "final_text": str(ai.content).strip(), "next_step": "final"}

    return agent
