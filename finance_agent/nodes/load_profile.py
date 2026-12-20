"""Spec step 1: check the user exists, take that user's rows, load the cached profile or build and cache it.

This is the only node that touches the full dataset, and it hands on one user's slice.
"""

from __future__ import annotations

from collections.abc import Callable

from ..contracts import Flag, UserContext, build_payload
from ..data import TransactionData, build_profile, watermark
from ..errors import UserNotFound
from ..memory import UserMemory
from ..state import RunState


def make_load_profile(store: TransactionData, memory: UserMemory) -> Callable[[RunState], dict]:
    def load_profile(s: RunState) -> dict:
        uid = s.get("user_id")
        if not isinstance(uid, str) or not store.has_user(uid):
            # Same answer for "never existed" and "malformed": nothing to learn about other ids.
            return {"result": build_payload(
                user_name=None,
                response=UserNotFound.public_message,
                guardrail_flags=[Flag.INVALID_USER.value],
                error={"code": UserNotFound.code, "message": UserNotFound.public_message},
            )}
        df = store.user_frame(uid)
        profile, hit = memory.get_or_build_profile(
            uid, lambda: build_profile(df), watermark=watermark(df), data_version=store.version
        )
        return {"user_ctx": UserContext(uid, df, profile), "profile_cache_hit": hit}

    return load_profile
