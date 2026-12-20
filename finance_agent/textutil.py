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
