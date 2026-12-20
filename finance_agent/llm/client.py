"""AgentLLM: primary model, fallback model, retry with backoff, request deadline, circuit breaker.

Each model is anything with `.invoke(messages) -> AIMessage` (a LangChain chat model with tools
bound, or the mock). Retrying is done here rather than inside the library (`max_retries=0`), so the
backoff, `Retry-After` handling and the request deadline are explicit and testable.

Failures become PipelineError subclasses (LLMUnavailable / LLMTimeout) carrying no response bodies,
keys or prompts. The caller (graph `agent` node) turns them into the deterministic fallback path.
"""

from __future__ import annotations

import os
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from langchain_core.messages import AIMessage, BaseMessage

from ..config import Config
from ..errors import LLMError, LLMMalformedOutput, LLMRateLimited, LLMTimeout, LLMUnavailable
from ..resilience import BreakerSet
from .retry import call_with_retry

_RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504, 529}


class Invokable(Protocol):
    def invoke(self, messages: Sequence[BaseMessage]) -> AIMessage: ...


@dataclass(frozen=True)
class LLMResult:
    message: AIMessage
    model: str
    tokens: int = 0


def is_retryable(exc: Exception) -> bool:
    if isinstance(exc, LLMError):
        return exc.retryable
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status in _RETRY_STATUS
    names = {c.__name__ for c in type(exc).__mro__}
    return bool(names & {"TimeoutException", "ConnectError", "ReadError", "RemoteProtocolError",
                         "TimeoutError", "ConnectionError", "NetworkError"})


def retry_after_s(exc: Exception) -> float | None:
    headers = getattr(exc, "headers", None)
    try:
        raw = headers.get("retry-after") if headers is not None else None
        return float(raw) if raw is not None else None
    except (ValueError, TypeError, AttributeError):
        return None


def _as_pipeline_error(exc: Exception) -> LLMError:
    if isinstance(exc, LLMError):
        return exc
    status = getattr(exc, "status_code", None)
    if status == 429:
        return LLMRateLimited(f"http {status}")
    if status is not None:
        return LLMUnavailable(f"http {status}")
    return LLMUnavailable(type(exc).__name__)


def _validated(msg: Any) -> AIMessage:
    """A reply must carry text or a tool call; otherwise the model gave us nothing usable."""
    if not isinstance(msg, AIMessage):
        raise LLMMalformedOutput("not a chat message")
    if not msg.tool_calls and not msg.invalid_tool_calls and not str(msg.content or "").strip():
        raise LLMMalformedOutput("empty reply")
    return msg


def _tokens(msg: AIMessage) -> int:
    usage = getattr(msg, "usage_metadata", None) or {}
    total = usage.get("total_tokens") if isinstance(usage, dict) else None
    return int(total) if isinstance(total, (int, float)) else 0


class AgentLLM:
    def __init__(
        self,
        models: Sequence[tuple[str, Invokable]],
        *,
        attempts: int = 3,
        base_s: float = 0.5,
        breakers: BreakerSet | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        rng: Callable[[], float] = random.random,
    ) -> None:
        if not models:
            raise ValueError("at least one model is required")
        self._models = list(models)
        self._attempts, self._base_s = attempts, base_s
        self._breakers = breakers or BreakerSet()
        self._sleep, self._clock, self._rng = sleep, clock, rng

    def invoke(self, messages: Sequence[BaseMessage], deadline: float | None = None) -> LLMResult:
        """First model that answers wins. `deadline` is an absolute time on this object's clock."""
        timed_out = False
        for name, model in self._models:
            breaker = self._breakers.get(name)
            if not breaker.allow():
                continue
            try:
                msg = call_with_retry(
                    lambda m=model: _validated(m.invoke(list(messages))),
                    attempts=self._attempts, base_s=self._base_s, is_retryable=is_retryable,
                    retry_after=retry_after_s, deadline=deadline,
                    sleep=self._sleep, clock=self._clock, rng=self._rng,
                )
            except LLMTimeout:
                timed_out = True
                break  # the whole request is out of time; do not start another model
            except Exception as e:  # noqa: BLE001 - provider errors vary; all are handled the same way
                breaker.record_failure()
                err = _as_pipeline_error(e)
                timed_out = timed_out or isinstance(err, LLMTimeout)
                continue
            breaker.record_success()
            return LLMResult(msg, name, _tokens(msg))
        raise (LLMTimeout("llm deadline") if timed_out else LLMUnavailable("no model available"))


class _LazyOpenRouter:
    """Builds the real chat model on first use, so a missing key degrades to the fallback path
    at call time instead of breaking pipeline construction."""

    def __init__(self, name: str, cfg: Config, schemas: list[dict]) -> None:
        self.name, self._cfg, self._schemas = name, cfg, schemas
        self._model: Invokable | None = None

    def invoke(self, messages: Sequence[BaseMessage]) -> AIMessage:
        if self._model is None:
            key = os.environ.get(self._cfg.api_key_env, "")
            if not key:
                raise LLMUnavailable("no api key in environment")
            from langchain_openrouter import ChatOpenRouter  # imported late: not needed in mock mode

            chat = ChatOpenRouter(
                model=self.name,
                api_key=key,
                max_retries=0,  # we retry ourselves
                timeout=int(self._cfg.llm_call_timeout_s * 1000),
                temperature=0,
                max_completion_tokens=self._cfg.max_output_tokens,
            )
            self._model = chat.bind_tools(self._schemas)
        return self._model.invoke(list(messages))


def build_agent_llm(cfg: Config, tool_schemas: list[dict], *, models: Sequence[tuple[str, Invokable]] | None = None,
                    **kwargs: Any) -> AgentLLM:
    """Real OpenRouter models by default; `models` swaps in any others (the mock, test doubles)."""
    if models is None:
        if cfg.mock_llm:
            from .mock import FakeToolCallingModel

            models = [("mock", FakeToolCallingModel())]
        else:
            names = [cfg.agent_model] + ([cfg.fallback_model] if cfg.fallback_model != cfg.agent_model else [])
            models = [(n, _LazyOpenRouter(n, cfg, tool_schemas)) for n in names]
    return AgentLLM(
        models, attempts=cfg.llm_max_attempts, base_s=cfg.llm_backoff_base_s,
        breakers=BreakerSet(cfg.breaker_fail_threshold, cfg.breaker_reset_s), **kwargs,
    )
