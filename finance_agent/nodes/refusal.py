"""A blocked prompt gets the canned refusal. Nothing else runs, and the prompt is not remembered."""

from __future__ import annotations

from ..state import RunState


def refusal(s: RunState) -> dict:
    return {"final_text": s.get("refusal", "")}
