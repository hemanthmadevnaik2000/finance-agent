"""Repair ladder for ungrounded figures, step by step:

  1. if most of the answer is ungrounded -> straight to the deterministic template;
  2. else drop the offending sentences if what remains still reads correctly;
  3. else ask the LLM once more, naming the figures (done by the graph's repair node);
  4. a second failure -> template (also done by the repair node).

This module decides steps 1-3 for one draft; the graph owns the retry loop.
"""

from __future__ import annotations

from dataclasses import dataclass

from ...contracts import Flag
from .grounding import GroundingReport, drop_bad_sentences

MOST = 0.5


@dataclass(frozen=True)
class RepairPlan:
    action: str  # "pass" | "repair" | "template"
    text: str = ""
    offending: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()


def plan(rep: GroundingReport) -> RepairPlan:
    if rep.ok:
        return RepairPlan("pass", rep.text)
    labels = tuple(dict.fromkeys(rep.bad))[:8]
    if rep.ratio > MOST:
        return RepairPlan("template", offending=labels, flags=(Flag.UNGROUNDED_REMOVED.value,))
    trimmed = drop_bad_sentences(rep)
    if trimmed is not None:
        return RepairPlan("pass", trimmed, labels, (Flag.UNGROUNDED_REMOVED.value,))
    return RepairPlan("repair", offending=labels, flags=(Flag.UNGROUNDED_REMOVED.value,))
