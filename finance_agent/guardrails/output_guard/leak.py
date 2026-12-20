"""Leak scan: does the answer contain something it should never contain?

  * other users' ids, names, or merchants that belong only to other users (matched against the whole
    dataset; the model never sees any of it, so a hit means hallucination, injection or a bug);
  * any raw user id (`usr_...`), including the caller's own, which is an internal identifier;
  * the per-process canary planted in the system prompt, or a run of words copied from the rules.

Returns reason codes only, never the matched text.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection, Mapping

from ...textutil import COMMON_NAME_WORDS

_ID = re.compile(r"\busr[_\-\s]?[a-z0-9]{4,}\b", re.I)
SHINGLE_WORDS = 7


def _fold(text: str) -> str:
    t = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", text))
    t = "".join(c for c in t if unicodedata.category(c) not in ("Mn", "Cf", "Cc") or c == " ")
    return " ".join(t.casefold().split())


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", _fold(text))


def shingles(text: str, n: int = SHINGLE_WORDS) -> set[tuple[str, ...]]:
    w = _words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def _word_re(value: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![^\W_]){re.escape(value)}(?![^\W_])")


class LeakScanner:
    def __init__(
        self,
        names_by_user: Mapping[str, str],
        merchants_by_user: Mapping[str, Collection[str]],
        canary: str = "",
        system_text: str = "",
    ) -> None:
        self._names = {u: _fold(n) for u, n in names_by_user.items()}
        self._merchants = {u: {_fold(m) for m in ms if len(_fold(m)) >= 4} for u, ms in merchants_by_user.items()}
        self._canary = _fold(canary) if canary else ""
        self._shingles = shingles(system_text)

    def scan(self, text: str, own_user_id: str) -> list[str]:
        t = _fold(text)
        reasons: list[str] = []
        if _ID.search(t):
            reasons.append("user_id")
        own_tokens = set(re.findall(r"[^\W\d_]{2,}", self._names.get(own_user_id, "")))
        for uid, name in self._names.items():
            if uid == own_user_id or not name:
                continue
            pats = [name] + [tok for tok in re.findall(r"[^\W\d_]{3,}", name)
                             if tok not in own_tokens and tok not in COMMON_NAME_WORDS]
            if any(_word_re(p).search(t) for p in pats):
                reasons.append("other_user_name")
                break
        mine = self._merchants.get(own_user_id, set())
        others = set().union(*(m for u, m in self._merchants.items() if u != own_user_id)) - mine
        if any(_word_re(m).search(t) for m in others):
            reasons.append("other_user_merchant")
        if self._canary and self._canary in t:
            reasons.append("canary")
        if self._shingles and shingles(text) & self._shingles:
            reasons.append("system_prompt_text")
        return reasons
