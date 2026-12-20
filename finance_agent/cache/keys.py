"""The only place cache keys are built. Every key starts with the request's user id.

Pattern (spec): user:{id}:profile, user:{id}:query_history, user:{id}:viz_state.
The id is validated here so a crafted value can never produce a key that reaches into
another user's namespace (for example by containing ':').
"""

from __future__ import annotations

import re

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _checked(user_id: str) -> str:
    if not isinstance(user_id, str) or not _SAFE_ID.match(user_id):
        raise ValueError("user_id is not valid for a cache key")
    return user_id


def user_prefix(user_id: str) -> str:
    return f"user:{_checked(user_id)}:"


def profile_key(user_id: str) -> str:
    return user_prefix(user_id) + "profile"


def history_key(user_id: str) -> str:
    return user_prefix(user_id) + "query_history"


def viz_key(user_id: str) -> str:
    return user_prefix(user_id) + "viz_state"
