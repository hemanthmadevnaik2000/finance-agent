"""Circuit breaker shared by the LLM client and the remote guardrail models.

Leaf module: imports nothing from this package. It lives at the top level so that
`llm` and `guardrails` can both use it without importing each other.

States: closed (calls allowed) -> open after `fail_threshold` consecutive failures
(calls skipped) -> half-open after `reset_s` (one trial call) -> closed on success,
open again on failure. One breaker object tracks one dependency; use `BreakerSet`
to track several by key (for example one per model name).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"


class CircuitBreaker:
    def __init__(
        self,
        fail_threshold: int = 5,
        reset_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if fail_threshold < 1 or reset_s <= 0:
            raise ValueError("fail_threshold must be >= 1 and reset_s > 0")
        self._threshold = fail_threshold
        self._reset_s = reset_s
        self._clock = clock
        self._lock = threading.Lock()
        self._failures = 0
        self._opened_at = 0.0
        self._state = CLOSED
        self._trial_in_flight = False

    @property
    def state(self) -> str:
        with self._lock:
            return self._peek()

    def _peek(self) -> str:
        if self._state == OPEN and self._clock() - self._opened_at >= self._reset_s:
            return HALF_OPEN
        return self._state

    def allow(self) -> bool:
        """True if a call may go ahead. In half-open state only one trial call is allowed."""
        with self._lock:
            state = self._peek()
            if state == CLOSED:
                return True
            if state == HALF_OPEN and not self._trial_in_flight:
                self._state = HALF_OPEN
                self._trial_in_flight = True
                return True
            return False

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._state = CLOSED
            self._trial_in_flight = False

    def record_failure(self) -> None:
        with self._lock:
            self._trial_in_flight = False
            if self._state == HALF_OPEN:
                self._trip()
                return
            self._failures += 1
            if self._failures >= self._threshold:
                self._trip()

    def _trip(self) -> None:
        self._state = OPEN
        self._opened_at = self._clock()
        self._failures = 0


class BreakerSet:
    """One breaker per key (e.g. per model name), created on first use."""

    def __init__(self, fail_threshold: int = 5, reset_s: float = 30.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._args = (fail_threshold, reset_s, clock)
        self._lock = threading.Lock()
        self._items: dict[str, CircuitBreaker] = {}

    def get(self, key: str) -> CircuitBreaker:
        with self._lock:
            if key not in self._items:
                self._items[key] = CircuitBreaker(*self._args)
            return self._items[key]
