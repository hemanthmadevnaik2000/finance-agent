"""In-memory cache backend: TTL (absolute or sliding), LRU bound, thread-safe.

Locking: one short-lived mutex guards the dictionary itself; a fixed set of striped
locks serialises `get_or_build` / `update` per key without a lock object per key (so
memory stays bounded). Lock order is always stripe then mutex, so there is no deadlock.
The builder runs under the key's stripe lock: concurrent requests for the same missing
key wait for one build instead of repeating it.
"""

from __future__ import annotations

import copy
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class _Entry:
    value: Any
    ttl_s: float
    sliding: bool
    expires_at: float


class InMemoryCache:
    def __init__(
        self,
        max_entries: int = 3000,
        *,
        clock: Callable[[], float] = time.monotonic,
        lock_stripes: int = 64,
    ) -> None:
        if max_entries <= 0 or lock_stripes <= 0:
            raise ValueError("max_entries and lock_stripes must be > 0")
        self._max = max_entries
        self._clock = clock
        self._data: OrderedDict[str, _Entry] = OrderedDict()
        self._mutex = threading.RLock()
        self._stripes = [threading.RLock() for _ in range(lock_stripes)]
        self._hits = self._misses = self._expired = self._evicted = self._stale = 0

    # --- internals -------------------------------------------------------------
    def _stripe(self, key: str) -> threading.RLock:
        return self._stripes[hash(key) % len(self._stripes)]

    def _lookup(self, key: str) -> _Entry | None:
        """Live entry or None. Drops expired entries; refreshes sliding ones (call under mutex)."""
        entry = self._data.get(key)
        if entry is None:
            return None
        now = self._clock()
        if now >= entry.expires_at:
            del self._data[key]
            self._expired += 1
            return None
        if entry.sliding:
            entry.expires_at = now + entry.ttl_s
        self._data.move_to_end(key)
        return entry

    def _store(self, key: str, value: Any, ttl_s: float, sliding: bool) -> None:
        if not ttl_s or ttl_s <= 0:
            raise ValueError("ttl_s must be > 0")
        with self._mutex:
            self._data[key] = _Entry(copy.deepcopy(value), ttl_s, sliding, self._clock() + ttl_s)
            self._data.move_to_end(key)
            while len(self._data) > self._max:
                self._data.popitem(last=False)
                self._evicted += 1

    # --- interface -------------------------------------------------------------
    def get(self, key: str) -> Any | None:
        with self._mutex:
            entry = self._lookup(key)
            if entry is None:
                self._misses += 1
                return None
            self._hits += 1
            return copy.deepcopy(entry.value)

    def set(self, key: str, value: Any, ttl_s: float, *, sliding: bool = False) -> None:
        self._store(key, value, ttl_s, sliding)

    def delete(self, key: str) -> bool:
        with self._mutex:
            return self._data.pop(key, None) is not None

    def delete_prefix(self, prefix: str) -> int:
        with self._mutex:
            doomed = [k for k in self._data if k.startswith(prefix)]
            for k in doomed:
                del self._data[k]
            return len(doomed)

    def get_or_build(
        self,
        key: str,
        builder: Callable[[], Any],
        ttl_s: float,
        *,
        sliding: bool = False,
        is_fresh: Callable[[Any], bool] | None = None,
    ) -> tuple[Any, bool]:
        with self._stripe(key):
            with self._mutex:
                entry = self._lookup(key)
                if entry is not None:
                    if is_fresh is None or is_fresh(entry.value):
                        self._hits += 1
                        return copy.deepcopy(entry.value), True
                    self._stale += 1
                self._misses += 1
            value = builder()  # outside the dict mutex so other keys keep moving
            self._store(key, value, ttl_s, sliding)
            return copy.deepcopy(value), False

    def update(
        self, key: str, fn: Callable[[Any | None], Any], ttl_s: float, *, sliding: bool = False
    ) -> Any:
        with self._stripe(key):
            with self._mutex:
                entry = self._lookup(key)
                current = copy.deepcopy(entry.value) if entry is not None else None
            new = fn(current)
            self._store(key, new, ttl_s, sliding)
            return copy.deepcopy(new)

    def stats(self) -> dict[str, int]:
        with self._mutex:
            return {
                "size": len(self._data), "hits": self._hits, "misses": self._misses,
                "expired": self._expired, "evicted": self._evicted, "stale_rejected": self._stale,
            }
