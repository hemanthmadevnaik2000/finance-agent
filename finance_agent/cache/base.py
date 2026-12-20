"""The cache interface. Everything above this layer talks to `CacheBackend`, never to a dict.

Semantics every backend must provide (an in-memory backend ships here; Redis would be a
second implementation of the same interface):

* Values are copied on the way in and out, so callers can never mutate cached state.
* `ttl_s` is a time-to-live. With `sliding=True` every read or write restarts the clock;
  otherwise the entry expires `ttl_s` after it was written (absolute).
* `get_or_build` runs the builder at most once per key at a time (no thundering herd) and
  reports whether the value came from the cache. `is_fresh` lets the caller reject a stale
  cached value, which is then rebuilt and reported as a miss.
* `update` is an atomic read-modify-write for one key (a Redis backend would use
  WATCH/MULTI or a Lua script).
"""

from __future__ import annotations

from typing import Any, Callable, Protocol, runtime_checkable


@runtime_checkable
class CacheBackend(Protocol):
    def get(self, key: str) -> Any | None: ...

    def set(self, key: str, value: Any, ttl_s: float, *, sliding: bool = False) -> None: ...

    def delete(self, key: str) -> bool: ...

    def delete_prefix(self, prefix: str) -> int: ...

    def get_or_build(
        self,
        key: str,
        builder: Callable[[], Any],
        ttl_s: float,
        *,
        sliding: bool = False,
        is_fresh: Callable[[Any], bool] | None = None,
    ) -> tuple[Any, bool]: ...

    def update(
        self, key: str, fn: Callable[[Any | None], Any], ttl_s: float, *, sliding: bool = False
    ) -> Any: ...

    def stats(self) -> dict[str, int]: ...
