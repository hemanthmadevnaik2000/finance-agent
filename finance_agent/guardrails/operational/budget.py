"""Token budget: keep a request's prompt under the configured size by trimming the oldest history.

Token counts are estimated (about 4 characters per token); the point is to bound cost and latency,
not to match a provider's tokenizer exactly. Trimming never touches the system rules or the user's
question, only the optional few-shot history.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")
CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    return -(-len(text) // CHARS_PER_TOKEN)


def fit_history(
    entries: Sequence[T],
    size_of: Callable[[T], int],
    *,
    max_chars: int,
) -> tuple[list[T], bool]:
    """Keep the newest entries whose total size fits `max_chars`. Returns (kept, trimmed)."""
    kept: list[T] = []
    used = 0
    for entry in reversed(entries):
        size = size_of(entry)
        if used + size > max_chars:
            break
        kept.append(entry)
        used += size
    kept.reverse()
    return kept, len(kept) < len(entries)
