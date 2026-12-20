"""Build the LangGraph StateGraph: nodes are passed in, this file only wires them and routes between them.

    START -> load_profile --(unknown user)--------------------------------> finalize -> END
                  |
                  v
             input_guard --(blocked)--> refusal --------------------------> finalize
                  |
                  v
             build_context -> agent --(tool calls)--> tools -> agent ...   (capped by max_graph_steps)
                                |  \\--(malformed JSON, once)--> agent
                                |   \\--(LLM down / timeout / budget)--> fallback_router -> output_guard
                                v
                          output_guard --(ok)--> finalize
                                |
                                \\--(rejected)--> repair --(retry once)--> agent
                                                     \\--(template)------> finalize
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

from langgraph.graph import END, START, StateGraph

from .state import RunState

REQUIRED_NODES = (
    "load_profile", "input_guard", "build_context", "agent", "tools",
    "fallback_router", "output_guard", "repair", "refusal", "finalize",
)


def after_load_profile(s: RunState) -> str:
    return "finalize" if s.get("result") else "input_guard"


def after_input_guard(s: RunState) -> str:
    return "refusal" if s.get("blocked") else "build_context"


def after_agent(s: RunState) -> str:
    return {"tools": "tools", "final": "output_guard", "retry": "agent", "fallback": "fallback_router"}[s["next_step"]]


def after_output_guard(s: RunState) -> str:
    return "repair" if s["next_step"] == "repair" else "finalize"


def after_repair(s: RunState) -> str:
    return "agent" if s["next_step"] == "agent" else "finalize"


def build_graph(nodes: Mapping[str, Callable[[RunState], dict]]):
    missing = [n for n in REQUIRED_NODES if n not in nodes]
    if missing:
        raise ValueError(f"missing graph nodes: {missing}")
    g = StateGraph(RunState)
    for name in REQUIRED_NODES:
        g.add_node(name, nodes[name])

    g.add_edge(START, "load_profile")
    g.add_conditional_edges("load_profile", after_load_profile, ["finalize", "input_guard"])
    g.add_conditional_edges("input_guard", after_input_guard, ["refusal", "build_context"])
    g.add_edge("build_context", "agent")
    g.add_conditional_edges("agent", after_agent, ["tools", "output_guard", "agent", "fallback_router"])
    g.add_edge("tools", "agent")
    g.add_edge("fallback_router", "output_guard")
    g.add_conditional_edges("output_guard", after_output_guard, ["repair", "finalize"])
    g.add_conditional_edges("repair", after_repair, ["agent", "finalize"])
    g.add_edge("refusal", "finalize")
    g.add_edge("finalize", END)
    return g.compile()
