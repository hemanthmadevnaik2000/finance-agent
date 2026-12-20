"""Composition root: `TransactionRAGPipeline(df).run(user_id, prompt)` returns the result JSON (a dict).

Everything is built here and injected into the nodes, so any part (LLM, guards, cache, audit log) can be
swapped in tests. `run` never raises: any failure becomes a generic structured error, and the details
go only to the audit log under the request id.
"""

from __future__ import annotations

import secrets
import time
from collections.abc import Callable
from datetime import date

import pandas as pd

from .cache import CacheBackend, InMemoryCache
from .config import Config, load_config
from .contracts import Flag, ResultPayload, build_payload
from .data import TransactionData
from .errors import PipelineError
from .graph import build_graph
from .guardrails.input_guard import InputGuard, build_input_guard
from .guardrails.output_guard import LeakScanner, OutputGuard
from .llm.prompts import SYSTEM_TEMPLATE
from .llm import AgentLLM, build_agent_llm
from .memory import UserMemory
from .nodes.agent import make_agent
from .nodes.build_context import make_build_context
from .nodes.fallback_router import make_fallback_router
from .nodes.finalize import make_finalize
from .nodes.input_guard import make_input_guard
from .nodes.load_profile import make_load_profile
from .nodes.output_guard import OutputChecker, make_output_guard
from .nodes.refusal import refusal
from .nodes.repair import make_repair
from .nodes.tools_node import make_tools_node
from .observability import AuditLog, Redactor, new_request_id
from .periods import parse_today
from .tools import tool_schemas

RECURSION_LIMIT = 40  # a safety net above max_graph_steps; real limits are enforced by the nodes


class TransactionRAGPipeline:
    def __init__(
        self,
        df: pd.DataFrame,
        config: Config | None = None,
        *,
        llm: AgentLLM | None = None,
        input_guard: InputGuard | None = None,
        output_guard: OutputChecker | None = None,
        cache: CacheBackend | None = None,
        audit: AuditLog | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = cfg = config or load_config()
        self._clock = clock
        self.store = TransactionData(df)
        self.memory = UserMemory(
            cache or InMemoryCache(max_entries=cfg.cache_max_users * 3),
            profile_ttl_s=cfg.profile_ttl_s, history_ttl_s=cfg.history_ttl_s, max_turns=cfg.history_max_turns,
        )
        self.redactor = Redactor(self.store.pii)
        self.audit = audit if audit is not None else AuditLog(cfg.audit_log_path, self.redactor)
        names = {u: str(self.store.user_frame(u)["user_name"].iloc[0]) for u in self.store.user_ids}
        self.input_guard = input_guard or build_input_guard(cfg, names, redact=self.redactor.redact)
        self.llm = llm or build_agent_llm(cfg, tool_schemas())
        today: date = parse_today(cfg.today)
        self._canary = "cnry-" + secrets.token_hex(8)  # planted in the system prompt; must never come back out
        merchants = {u: set(self.store.user_frame(u)["merchant_name"].astype(str)) for u in self.store.user_ids}
        self.output_guard = output_guard or OutputGuard(
            LeakScanner(names, merchants, self._canary, SYSTEM_TEMPLATE), today)
        version = self.store.version
        self._graph = build_graph({
            "load_profile": make_load_profile(self.store, self.memory),
            "input_guard": make_input_guard(self.input_guard),
            "build_context": make_build_context(self.memory, cfg.today, cfg.max_input_tokens, self._canary),
            "agent": make_agent(self.llm, cfg.max_graph_steps, clock),
            "tools": make_tools_node(cfg.output_dir, today, version, cfg.max_charts),
            "fallback_router": make_fallback_router(cfg.output_dir, today, version, cfg.max_charts),
            "output_guard": make_output_guard(self.output_guard),
            "repair": make_repair(),
            "refusal": refusal,
            "finalize": make_finalize(self.memory, self.audit, clock),
        })

    def warm_up(self) -> bool:
        """Load the local jailbreak classifier now so the first request does not pay for it."""
        return self.input_guard.warm_up()

    def run(self, user_id: str, prompt: str) -> ResultPayload:
        started = self._clock()
        request_id = new_request_id()
        state = {
            "request_id": request_id, "user_id": user_id, "prompt": prompt if isinstance(prompt, str) else str(prompt),
            "started": started, "deadline": started + self.config.request_deadline_s,
            "messages": [], "steps": 0, "tokens": 0, "json_retry_used": False, "repair_attempts": 0,
            "blocked": False, "tool_results": [], "charts": [], "flags": [], "ops": [], "chart_calls": [],
        }
        try:
            out = self._graph.invoke(state, config={"recursion_limit": RECURSION_LIMIT})
            return out["result"]
        except Exception as e:  # noqa: BLE001 - the boundary: nothing escapes as a stack trace
            code = e.code if isinstance(e, PipelineError) else "internal_error"
            message = e.public_message if isinstance(e, PipelineError) else PipelineError.public_message
            payload = build_payload(
                user_name=None, response=message, latency_ms=int((self._clock() - started) * 1000),
                guardrail_flags=[Flag.INTERNAL_ERROR.value], error={"code": code, "message": message},
            )
            self.audit.record(request_id=request_id, user_id=user_id if isinstance(user_id, str) else "",
                              outcome="error", error_code=f"{code}:{type(e).__name__}",
                              latency_ms=payload["latency_ms"], flags=payload["guardrail_flags"])
            return payload
