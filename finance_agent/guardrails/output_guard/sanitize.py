"""Remove anything in the answer that could act on its own: images and links (exfiltration), HTML,
code blocks, raw tool-call JSON, tool-data tags and control characters. The text is shown to the user
as plain text, so none of this is ever needed."""

from __future__ import annotations

import re
import unicodedata

_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_URL = re.compile(r"\b(?:https?://|www\.)\S+", re.I)
_TAG = re.compile(r"</?\s*[a-zA-Z][^>]{0,200}>")
_FENCE = re.compile(r"```.*?```", re.S)
_TOOL_JSON = re.compile(r"\{\s*\"(?:name|tool|function|arguments|tool_calls?)\"\s*:[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", re.S)
_MD_NOISE = re.compile(r"(?m)^\s{0,3}(?:#{1,6}\s+|>\s+)")


def sanitize(text: str) -> tuple[str, bool]:
    """(clean text, whether anything was changed besides whitespace)."""
    original = text
    t = unicodedata.normalize("NFKC", text)
    t = "".join(c for c in t if c in "\n\t" or unicodedata.category(c)[0] != "C")
    t = _FENCE.sub(" ", t)
    t = _IMAGE.sub(" ", t)
    t = _LINK.sub(r"\1", t)
    t = _TOOL_JSON.sub(" ", t)
    t = _TAG.sub(" ", t)  # before URLs, so a tag's attribute URL goes with the tag
    t = _URL.sub(" ", t)
    t = _MD_NOISE.sub("", t)
    t = t.replace("**", "").replace("__", "")
    cleaned = " ".join(t.split())
    changed = " ".join(unicodedata.normalize("NFKC", original).split()) != cleaned
    return cleaned, changed
