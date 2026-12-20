"""Retry with exponential backoff and jitter; honors Retry-After and a request deadline.

Generic on purpose: it knows nothing about LangChain or HTTP. The caller says which
exceptions are retryable and (optionally) how long the server asked us to wait.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from typing import TypeVar

from ..errors import LLMTimeout

T = TypeVar("T")


def backoff_delay(attempt: int, base_s: float, max_s: float, rng: Callable[[], float]) -> float:
    """Exponential growth with 'equal jitter': half fixed, half random (never zero, never a herd)."""
    ceiling = min(max_s, base_s * (2 ** attempt))
    return ceiling / 2 + rng() * ceiling / 2


def call_with_retry(
    fn: Callable[[], T],
    *,
    attempts: int,
    base_s: float,
    is_retryable: Callable[[Exception], bool],
    deadline: float | None = None,  # absolute time on `clock`; None = no deadline
    max_s: float = 8.0,
    retry_after: Callable[[Exception], float | None] = lambda e: None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    rng: Callable[[], float] = random.random,
) -> T:
    """Call `fn` up to `attempts` times. Re-raises the last error; raises LLMTimeout if the deadline passes.

    A server-supplied Retry-After is respected but capped at `max_s`; if waiting would run past the
    deadline we stop immediately instead of sleeping and failing anyway.
    """
    if attempts < 1:
        raise ValueError("attempts must be >= 1")
    last: Exception | None = None
    for attempt in range(attempts):
        if deadline is not None and clock() >= deadline:
            raise LLMTimeout("request deadline reached before the call") from last
        try:
            return fn()
        except Exception as e:
            if not is_retryable(e):
                raise
            last = e
            if attempt == attempts - 1:
                break
            wait = backoff_delay(attempt, base_s, max_s, rng)
            hinted = retry_after(e)
            if hinted is not None:
                wait = max(wait, min(float(hinted), max_s))
            if deadline is not None and clock() + wait >= deadline:
                raise LLMTimeout("request deadline would pass during backoff") from e
            sleep(wait)
    assert last is not None
    raise last
