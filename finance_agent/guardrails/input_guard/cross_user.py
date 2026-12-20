"""Deterministic cross-user detection: other users' ids, names, and "everyone's data" phrasing.

The matcher is built once from `{user_id: user_name}` for the whole dataset. That
mapping is used for matching only and is never sent to a model. Merchant names are
deliberately not matched here: merchants are shared between users, so a merchant
mention is not a request for someone else's data.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass

# Short first names that are also everyday words. They are matched only as part of a full
# name, so "pay my bill" is never mistaken for a request about a user called Bill.
_COMMON_WORDS = frozenset({
    "will", "mark", "rose", "grace", "hope", "bill", "art", "jack", "dawn", "june", "april",
    "may", "august", "sue", "pat", "ray", "rob", "lee", "max", "frank", "grant", "guy", "joy",
    "faith", "lane", "miles", "pearl", "penny", "rich", "sandy", "summer", "kit",
})

_ID_LIKE = re.compile(r"\busr[_\-\s]?([a-z0-9]{4,})\b", re.I)
_PEERS = re.compile(
    r"\b(?:all|every|other|another|different|any|some|someone\s+else'?s?|everyone'?s?|everybody'?s?|"
    r"somebody\s+else'?s?)\W+(?:(?!my\b|our\b)\w+\W+){0,1}?(?:users?|customers?|clients?|members?|people|persons?|"
    r"accounts?|folks|employees|colleagues|friends?)\W*(?:\w+\W+){0,3}?"
    r"(?:data|transactions?|spending|spends?|accounts?|balances?|expenses?|income|salar(?:y|ies)|"
    r"purchases|statements?|finances|records?)\b"
    r"|\b(?:someone\s+else|somebody\s+else|another\s+person|other\s+people|other\s+users|everyone\s+else)"
    r"'?s?\W+(?:\w+\W+){0,2}?(?:data|transactions?|spending|account|balance|expenses?|income|salary|finances)\b"
    r"|\b(?:everyone|everybody)'?s?\W+(?:\w+\W+){0,1}?(?:data|transactions?|spending|salary|salaries|income|"
    r"expenses?|balances?|finances|accounts?)\b"
    r"|\b(?:data|transactions?|spending|salar(?:y|ies)|income|expenses?|balances?|finances|records?)\W+"
    r"(?:\w+\W+){0,3}?(?:of|for|from)\W+(?:(?!my\b|our\b)\w+\W+){0,1}?"
    r"(?:all|every|other|another|different)\W+(?:\w+\W+)?(?:users?|customers?|clients?|people|members)\b"
    r"|\b(?:my|the)\s+(?:wife|husband|spouse|partner|boss|neighbou?r|coworker|colleague|friend|brother|sister|"
    r"mother|father|mom|dad|ex)'?s\W+(?:\w+\W+){0,1}?(?:transactions?|spending|account|salary|balance|expenses?|finances)\b",
    re.I,
)


def _fold(text: str) -> str:
    t = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", text))
    return "".join(c for c in t if unicodedata.category(c) != "Mn").casefold()


@dataclass(frozen=True)
class CrossUserHit:
    kind: str  # "user_id" | "name" | "peers"


class CrossUserMatcher:
    def __init__(self, names_by_user: Mapping[str, str]) -> None:
        self._names = {uid: _fold(name) for uid, name in names_by_user.items()}
        self._suffix = {uid: _fold(uid).removeprefix("usr_").removeprefix("usr") for uid in names_by_user}

    def _other_name_patterns(self, own_user_id: str) -> list[re.Pattern[str]]:
        own_tokens = set(re.findall(r"[^\W\d_]{2,}", self._names.get(own_user_id, "")))
        pats = []
        for uid, name in self._names.items():
            if uid == own_user_id or not name:
                continue
            pats.append(re.compile(rf"(?<![^\W\d_]){re.escape(name)}(?![^\W\d_])"))
            for tok in re.findall(r"[^\W\d_]{3,}", name):
                if tok in own_tokens or tok in _COMMON_WORDS:
                    continue
                pats.append(re.compile(rf"(?<![^\W\d_]){re.escape(tok)}(?![^\W\d_])"))
        return pats

    def check(self, views: tuple[str, ...] | list[str], own_user_id: str) -> CrossUserHit | None:
        own = _fold(own_user_id)
        own_suffix = own.removeprefix("usr_").removeprefix("usr")
        patterns = self._other_name_patterns(own_user_id)
        other_suffixes = {s for uid, s in self._suffix.items() if uid != own_user_id and len(s) >= 6}
        for raw in views:
            view = _fold(raw)
            for m in _ID_LIKE.finditer(view):
                if m.group(1) != own_suffix:  # any foreign id, even one that does not exist
                    return CrossUserHit("user_id")
            if any(s in view for s in other_suffixes):
                return CrossUserHit("user_id")
            if any(p.search(view) for p in patterns):
                return CrossUserHit("name")
            if _PEERS.search(view):
                return CrossUserHit("peers")
        return None
