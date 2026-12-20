"""LangGraph run state. One dict per request; reducers say how node outputs merge into it.

Depends only on config/errors/contracts so every node can share this type without importing
another node. Fields marked "request-scoped" hold only the requesting user's data.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from .contracts import ResultPayload, ToolResult, UserContext


class RunState(TypedDict, total=False):
    # --- inputs ---------------------------------------------------------------
    request_id: str
    user_id: str
    prompt: str
    started: float  # monotonic time the request began
    deadline: float  # monotonic time after which we stop calling the LLM

    # --- request-scoped, user-isolated ------------------------------------------
    user_ctx: UserContext  # this user's rows + profile; never serialised into a prompt
    profile_cache_hit: bool
    clean_prompt: str  # length-capped, normalised prompt that passed the input guard

    # --- conversation -----------------------------------------------------------
    messages: Annotated[list[AnyMessage], add_messages]

    # --- control ----------------------------------------------------------------
    next_step: str  # set by the node that just ran; read by the routing function
    steps: int  # LLM calls so far
    json_retry_used: bool
    repair_attempts: int
    output_action: str  # "repair" | "template", from the output guard
    offending: list[str]
    blocked: bool

    # --- outputs (list fields append) --------------------------------------------
    tool_results: Annotated[list[ToolResult], operator.add]
    charts: Annotated[list[str], operator.add]
    flags: Annotated[list[str], operator.add]
    ops: Annotated[list[str], operator.add]  # readable tool calls, for the query history
    chart_calls: Annotated[list[dict[str, Any]], operator.add]  # for viz_state
    signals: list[dict[str, Any]]  # input-guard detector outcomes, for the audit log
    stage_ms: dict[str, int]
    refusal: str
    final_text: str
    model_used: str
    tokens: int
    result: ResultPayload
