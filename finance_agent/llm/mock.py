"""Offline stand-ins for the chat model: same `.invoke(messages) -> AIMessage` interface.

FakeToolCallingModel (MOCK_LLM=1): behaves like a model that always uses the right tools. On the first
turn it asks for the tools the keyword router picks; once tool results are in the conversation it writes
the answer with the deterministic narrator. The whole graph, including real tool execution, runs
unchanged on top of it.

ScriptedModel: replays a fixed list of replies or exceptions, for testing retry, fallback and the
malformed-output paths.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from ..narrate import HELP_TEXT, compose, decode_tool_result
from .router import route

_QUESTION = re.compile(r"<user_question>\n?(.*?)\n?</user_question>", re.S)


def _last_question(messages: Sequence[BaseMessage]) -> tuple[int, str]:
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if isinstance(m, HumanMessage):
            hit = _QUESTION.search(str(m.content))
            if hit:
                return i, hit.group(1).replace("&lt;", "<")
    return -1, ""


class FakeToolCallingModel:
    def invoke(self, messages: Sequence[BaseMessage]) -> AIMessage:
        idx, question = _last_question(messages)
        system = next((str(m.content) for m in messages if isinstance(m, SystemMessage)), "")
        today = (re.search(r"Today's date is (\d{4}-\d{2}-\d{2})", system) or [None, "2025-12-31"])[1]
        top = (re.search(r"top_category=([A-Z_]+)", system) or [None, None])[1]

        tool_msgs = [m for m in messages[idx + 1:] if isinstance(m, ToolMessage)]
        if tool_msgs:
            results = [r for r in (decode_tool_result(m.name or "", m.content) for m in tool_msgs) if r]
            return AIMessage(content=compose(results, charts=sum(len(r.chart_paths) for r in results)))

        plan = route(question, today, top)
        if not plan.calls:
            return AIMessage(content=HELP_TEXT)
        return AIMessage(content="", tool_calls=[
            {"name": c.name, "args": c.args, "id": f"mock_{n}", "type": "tool_call"}
            for n, c in enumerate(plan.calls)
        ])


class ScriptedModel:
    """Each call returns (or raises) the next scripted item; the last one repeats."""

    def __init__(self, script: Sequence[AIMessage | Exception]) -> None:
        self._script = list(script)
        self.calls = 0
        self.seen: list[list[BaseMessage]] = []

    def invoke(self, messages: Sequence[BaseMessage]) -> AIMessage:
        self.seen.append(list(messages))
        item = self._script[min(self.calls, len(self._script) - 1)]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        # A fresh copy each time: the graph's message reducer treats a repeated message id as an update.
        return item.model_copy(deep=True, update={"id": None})
