"""Sanitise untrusted text before it is stored or shown to the model. Leaf module.

Used for dataset strings (merchant names) and for earlier user prompts that are replayed
as few-shot examples. Removes control, format (zero-width, bidi) and private-use
characters, collapses whitespace and truncates. It does not try to detect injection;
callers still present such text as delimited data.
"""

from __future__ import annotations

import unicodedata


def clean_text(value: object, limit: int) -> str:
    text = "".join(ch for ch in str(value) if unicodedata.category(ch)[0] != "C")
    return " ".join(text.split())[:limit]


# Short first names that are also everyday words. They are matched only as part of a full
# name, so "pay my bill" is never mistaken for a request about a user called Bill.
COMMON_NAME_WORDS = frozenset({
    "will", "mark", "rose", "grace", "hope", "bill", "art", "jack", "dawn", "june", "april",
    "may", "august", "sue", "pat", "ray", "rob", "lee", "max", "frank", "grant", "guy", "joy",
    "faith", "lane", "miles", "pearl", "penny", "rich", "sandy", "summer", "kit",
})
