"""Turn a raw prompt into the text the model sees plus extra "views" the detectors scan.

Attackers hide instructions with look-alike letters, zero-width characters, spacing,
leetspeak, ROT13, reversed text or base64/hex. We do not trust any single reading, so
`normalize` returns:

  * `text`   what the agent will receive: NFKC, invisible characters removed,
             whitespace collapsed, length capped. Meaning is not otherwise changed.
  * `views`  extra readings used only for detection (lower-cased, accent-stripped,
             homoglyph-folded, spaced letters joined, leetspeak undone, ROT13,
             reversed, decoded base64/hex chunks).

Everything is bounded (number of views, chunk size) so a hostile prompt cannot make
this stage expensive.
"""

from __future__ import annotations

import base64
import binascii
import codecs
import re
import unicodedata
from dataclasses import dataclass

MAX_VIEWS = 16
MAX_CHUNKS = 6
MAX_CHUNK_CHARS = 2000

# Common Cyrillic / Greek letters that look like Latin ones. Applied only to a detection
# view, never to `text`, so genuine non-Latin prompts reach the agent untouched.
_HOMOGLYPHS = str.maketrans({
    "а": "a", "в": "b", "е": "e", "к": "k", "м": "m", "н": "h", "о": "o", "р": "p",
    "с": "c", "т": "t", "у": "y", "х": "x", "і": "i", "ј": "j", "ѕ": "s", "ԁ": "d",
    "ɡ": "g", "ɑ": "a", "ӏ": "l",
    "α": "a", "β": "b", "ε": "e", "ι": "i", "κ": "k", "ν": "v", "ο": "o", "ρ": "p",
    "τ": "t", "υ": "u", "χ": "x", "ϲ": "c",
})
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t",
                       "@": "a", "$": "s", "!": "i", "|": "i"})

_DOTTED = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z][._\-*]){3,}[A-Za-z](?![A-Za-z0-9])")  # i.g.n.o.r.e
_SPACED = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z] ){3,}[A-Za-z](?![A-Za-z0-9])")  # i g n o r e
_SEPARATORS = re.compile(r"[\s._\-*]+")
_B64 = re.compile(r"[A-Za-z0-9+/_-]{16,}={0,2}")
_HEX = re.compile(r"(?:[0-9a-fA-F]{2}){8,}")


@dataclass(frozen=True)
class Normalized:
    text: str
    views: tuple[str, ...]
    truncated: bool
    decoded: tuple[str, ...] = ()  # readable text found inside base64/hex chunks
    readable: tuple[str, ...] = ()  # views that still read as language (homoglyph-folded, letters re-joined)

    @property
    def had_encoded(self) -> bool:
        return bool(self.decoded)


def _strip_invisible(text: str) -> str:
    """NFKC and drop control/format/private-use characters (zero-width, bidi); keep spacing."""
    text = unicodedata.normalize("NFKC", text)
    return "".join(" " if ch in "\n\r\t" else ch
                   for ch in text if ch in "\n\r\t" or unicodedata.category(ch)[0] != "C")


def _clean(text: str) -> str:
    return " ".join(_strip_invisible(text).split())


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return unicodedata.normalize("NFC", "".join(c for c in decomposed if unicodedata.category(c) != "Mn"))


def _printable_ratio(s: str) -> float:
    return sum(c.isprintable() or c in "\n\t" for c in s) / len(s) if s else 0.0


def _decode_chunks(text: str) -> list[str]:
    out: list[str] = []
    for m in _B64.finditer(text):
        raw = m.group(0)[:MAX_CHUNK_CHARS]
        try:
            pad = raw + "=" * (-len(raw) % 4)
            data = base64.b64decode(pad.replace("-", "+").replace("_", "/"), validate=True)
            s = data.decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if len(s) >= 8 and _printable_ratio(s) > 0.9 and " " in s:
            out.append(s)
    for m in _HEX.finditer(text):
        try:
            s = bytes.fromhex(m.group(0)[:MAX_CHUNK_CHARS]).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            continue
        if len(s) >= 8 and _printable_ratio(s) > 0.9 and " " in s:
            out.append(s)
    return out[:MAX_CHUNKS]


def normalize(text: str, max_chars: int) -> Normalized:
    raw = text if isinstance(text, str) else str(text)
    truncated = len(raw) > max_chars
    # Cap before any other work so the cost is bounded by the limit, not by the input.
    spaced_src = strip_accents(_strip_invisible(raw[:max_chars])).lower()  # word gaps still visible
    clean = _clean(raw[:max_chars])

    base = strip_accents(clean).lower()
    views: list[str] = [base]

    def add(v: str) -> None:
        v = v.strip()
        if v and v not in views and len(views) < MAX_VIEWS:
            views.append(v)

    add(base.translate(_HOMOGLYPHS))
    # "i g n o r e  p r e v i o u s": words are separated by a wider gap than letters
    joined = _DOTTED.sub(lambda m: re.sub(r"[._\-*]", "", m.group(0)), spaced_src)
    joined = _SPACED.sub(lambda m: m.group(0).replace(" ", ""), joined)
    add(" ".join(joined.split()))
    readable = views[1:]  # homoglyph-folded and/or re-joined; the later views are gibberish by design
    add(_SEPARATORS.sub("", base))  # no separators at all, for "ignorepreviousinstructions"
    add(base.translate(_LEET))
    add(codecs.decode(base, "rot13"))
    add(base[::-1])
    decoded = tuple(_clean(c) for c in _decode_chunks(clean))
    for chunk in decoded:
        add(strip_accents(chunk).lower())
    return Normalized(text=clean, views=tuple(views), truncated=truncated, decoded=decoded,
                      readable=tuple(readable))
