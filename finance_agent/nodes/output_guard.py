"""Check the drafted answer before it reaches the user.

The checks themselves live in `guardrails.output_guard` and are handed in as an object with
`check(text, results, ctx) -> OutputVerdict`; this node only applies the verdict.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol

from ..contracts import OutputVerdict, ToolResult, UserContext
from ..state import RunState


class OutputChecker(Protocol):
    def check(self, text: str, results: Sequence[ToolResult], ctx: UserContext, asked: str = "") -> OutputVerdict: ...


def make_output_guard(checker: OutputChecker) -> Callable[[RunState], dict]:
    def output_guard(s: RunState) -> dict:
        verdict = checker.check(s.get("final_text", ""), s.get("tool_results", []), s["user_ctx"],
                                 asked=s.get("clean_prompt") or s.get("prompt", ""))
        if verdict.action == "pass":
            return {"final_text": verdict.text, "flags": list(verdict.flags), "next_step": "finalize"}
        return {"flags": list(verdict.flags), "output_action": verdict.action,
                "offending": list(verdict.offending), "next_step": "repair"}

    return output_guard
