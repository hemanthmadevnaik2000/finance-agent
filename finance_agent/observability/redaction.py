"""Remove PII from text before it is logged or sent to a remote service.

PII, for this exercise, is `user_name` and `merchant_name`. The redactor is built from
the dataset's own values, so it needs no name-recognition model. It also masks
e-mail addresses, phone-like numbers and long digit runs (card numbers), which users
may type into a prompt. Matching ignores case, accents and invisible characters, and
runs on a cleaned copy, so zero-width tricks cannot sneak a name past it.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

from ..contracts import PiiValues
from ..textutil import clean_text

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_PHONE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{8,}\d(?!\w)")
_BOUND = r"(?<![^\W_]){}(?![^\W_])"


def _fold(text: str) -> str:
    t = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", text))
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


def _alternation(values: Iterable[str]) -> re.Pattern[str] | None:
    items = sorted({_fold(v).strip() for v in values if v and _fold(v).strip()}, key=len, reverse=True)
    if not items:
        return None
    return re.compile(_BOUND.format("(?:" + "|".join(re.escape(v) for v in items) + ")"), re.I)


class Redactor:
    def __init__(self, pii: PiiValues, extra_names: Iterable[str] = ()) -> None:
        names = set(pii.names) | set(extra_names)
        tokens = {t for n in names for t in re.findall(r"[^\W\d_]{3,}", _fold(n))}
        self._merchants = _alternation(pii.merchants)
        self._names = _alternation(names | tokens)

    def redact(self, text: object, limit: int = 500) -> str:
        cleaned = _fold(clean_text(unicodedata.normalize("NFKC", str(text)), 20_000))
        if self._merchants:
            cleaned = self._merchants.sub("[MERCHANT]", cleaned)
        if self._names:
            cleaned = self._names.sub("[NAME]", cleaned)
        cleaned = _EMAIL.sub("[EMAIL]", cleaned)
        cleaned = _CARD.sub("[CARD]", cleaned)
        cleaned = _PHONE.sub("[PHONE]", cleaned)
        return cleaned[:limit]
