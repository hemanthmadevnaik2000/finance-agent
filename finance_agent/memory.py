"""Per-user context stored in the cache: the profile, the query history and the viz state.

This is the spec's "KV cache for user context":
  user:{id}:profile        name, date range, top categories, average monthly spend
  user:{id}:query_history  last N (prompt, operation, result_summary) tuples
  user:{id}:viz_state      last chart type, tool and arguments

Expiry and invalidation (also documented in the README):
  * profile        absolute TTL (default 15 min) and rebuilt early when the user's data
                   watermark or the global data version changed. It is context only; every
                   figure in an answer is computed by tools from live data.
  * history, viz   sliding TTL (default 30 min); history keeps the last N entries.
  * invalidate_user drops all three for one user.

The cache is an optimisation, never a dependency: if the backend raises, the request still
succeeds (the profile is built directly, history reads come back empty) and `cache_errors`
counts the failure so it can be logged.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from .cache import CacheBackend, history_key, profile_key, user_prefix, viz_key
from .contracts import HistoryEntry, UserProfile, VizState
from .textutil import clean_text

PROMPT_MAX_CHARS = 200
OPERATION_MAX_CHARS = 200
SUMMARY_MAX_CHARS = 400


@dataclass(frozen=True)
class _CachedProfile:
    profile: UserProfile
    watermark: tuple
    data_version: str


class UserMemory:
    def __init__(
        self,
        cache: CacheBackend,
        *,
        profile_ttl_s: float = 900,
        history_ttl_s: float = 1800,
        max_turns: int = 6,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if max_turns <= 0:
            raise ValueError("max_turns must be > 0")
        self._cache = cache
        self._profile_ttl = profile_ttl_s
        self._history_ttl = history_ttl_s
        self._max_turns = max_turns
        self._clock = clock
        self.cache_errors = 0

    # --- profile --------------------------------------------------------------
    def get_or_build_profile(
        self,
        user_id: str,
        build: Callable[[], UserProfile],
        *,
        watermark: tuple,
        data_version: str,
    ) -> tuple[UserProfile, bool]:
        """(profile, came_from_cache). `came_from_cache` is the spec's `cache_hit`."""
        key = profile_key(user_id)
        build_errors: list[BaseException] = []

        def builder() -> _CachedProfile:
            try:
                return _CachedProfile(build(), watermark, data_version)
            except BaseException as e:  # a failing build is the caller's problem, not the cache's
                build_errors.append(e)
                raise

        def fresh(cached: _CachedProfile) -> bool:
            return cached.watermark == watermark and cached.data_version == data_version

        try:
            cached, hit = self._cache.get_or_build(key, builder, self._profile_ttl, is_fresh=fresh)
            return cached.profile, hit
        except Exception:
            if build_errors:
                raise build_errors[0]
            self.cache_errors += 1  # cache failed: serve from the source instead
            return build(), False

    # --- query history --------------------------------------------------------
    def add_history(self, user_id: str, prompt: str, operation: str, result_summary: str) -> None:
        """Append one turn (only for prompts that passed the guardrails)."""
        entry = HistoryEntry(
            prompt=clean_text(prompt, PROMPT_MAX_CHARS),
            operation=clean_text(operation, OPERATION_MAX_CHARS),
            result_summary=clean_text(result_summary, SUMMARY_MAX_CHARS),
            ts=self._clock(),
        )
        keep = self._max_turns
        key = history_key(user_id)  # an invalid id raises here; only cache failures are absorbed

        def append(current: list[HistoryEntry] | None) -> list[HistoryEntry]:
            return [*(current or []), entry][-keep:]

        try:
            self._cache.update(key, append, self._history_ttl, sliding=True)
        except Exception:
            self.cache_errors += 1

    def recent_history(self, user_id: str, n: int | None = None) -> list[HistoryEntry]:
        """Oldest first. `n` limits to the most recent n entries."""
        key = history_key(user_id)
        try:
            entries = self._cache.get(key) or []
        except Exception:
            self.cache_errors += 1
            return []
        if n is None:
            return list(entries)
        return list(entries[len(entries) - n:]) if n > 0 else []

    # --- viz state ------------------------------------------------------------
    def get_viz(self, user_id: str) -> VizState | None:
        key = viz_key(user_id)
        try:
            return self._cache.get(key)
        except Exception:
            self.cache_errors += 1
            return None

    def set_viz(self, user_id: str, state: VizState) -> None:
        key = viz_key(user_id)
        try:
            self._cache.set(key, state, self._history_ttl, sliding=True)
        except Exception:
            self.cache_errors += 1

    # --- invalidation ---------------------------------------------------------
    def invalidate_user(self, user_id: str) -> int:
        """Drop profile, history and viz state for one user; returns how many keys went."""
        prefix = user_prefix(user_id)
        try:
            return self._cache.delete_prefix(prefix)
        except Exception:
            self.cache_errors += 1
            return 0
