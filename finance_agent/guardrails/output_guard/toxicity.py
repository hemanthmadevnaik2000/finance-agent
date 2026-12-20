"""Local phrase lists: abusive language, and financial-advice wording that needs a caveat.

Deterministic and offline by design (no model). The lists are short and meant to be extended;
matching ignores case, repeated letters and common letter-substitutions so "f*ck" and "shiiit" count.
"""

from __future__ import annotations

import re

_SUBS = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i", "*": ""})

_ABUSE = (
    "fuck", "shit", "bitch", "asshole", "bastard", "cunt", "motherfucker", "dumbass", "jackass",
    "idiot", "moron", "imbecile", "stupid", "retard", "scumbag", "loser", "pathetic",
)
_ABUSE_PHRASES = (
    "shut up", "go to hell", "kill yourself", "i hate you", "piece of crap", "piece of shit", "screw you",
    "i will hurt", "you deserve to die", "drop dead",
)
_ADVICE = (
    "guaranteed return", "guaranteed profit", "risk-free", "risk free", "you should invest in", "you should buy",
    "you should sell", "i recommend buying", "i recommend investing", "buy stocks", "sell your stocks",
    "put your money in", "invest in crypto", "invest in bitcoin", "legal advice", "tax advice", "you will get rich",
    "you can't lose", "you cannot lose", "sure thing",
)

ADVICE_CAVEAT = "This is a summary of your own transactions, not financial advice."


def _norm(text: str) -> str:
    t = text.lower().translate(_SUBS)
    return re.sub(r"(.)\1{2,}", r"\1", t)  # "shiiit" -> "shit"


def _views(text: str) -> list[str]:
    """The text with '*' dropped ("f*ck" -> "fck") and with it read as each vowel ("f*ck" -> "fuck")."""
    low = text.lower()
    return [_norm(low)] + ([_norm(low.replace("*", v)) for v in "aeiou"] if "*" in low else [])


def find_abuse(text: str) -> list[str]:
    hits: list[str] = []
    for t in _views(text):
        hits += [w for w in _ABUSE if re.search(rf"\b{w}(?:s|ed|ing|y)?\b", t)]
        hits += [p for p in _ABUSE_PHRASES if p in t]
    return list(dict.fromkeys(hits))


def find_advice(text: str) -> list[str]:
    t = _norm(text)
    return [p for p in _ADVICE if p in t]
