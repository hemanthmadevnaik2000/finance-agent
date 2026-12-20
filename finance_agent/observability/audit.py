"""JSONL audit log: one line per request with user_id, redacted text, latency and flags.

Fields are whitelisted, so a new field cannot leak by accident. Free text (prompt,
response summary) goes through the `Redactor`, which replaces names with [NAME] and
merchants with [MERCHANT]. `user_name` is never a field. The file path is fixed by
configuration and never built from user data. Writing is best effort: a full disk or
a permissions problem is counted in `failed` and never fails the request.
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .redaction import Redactor

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
TEXT_LIMIT = 300


def new_request_id() -> str:
    return uuid.uuid4().hex[:16]


class AuditLog:
    def __init__(self, path: Path | str | None, redactor: Redactor) -> None:
        self._path = Path(path) if path else None
        self._redactor = redactor
        self._lock = threading.Lock()
        self.written = 0
        self.failed = 0

    def record(
        self,
        *,
        request_id: str,
        user_id: str,
        outcome: str,  # answered | blocked | error | fallback
        prompt: str = "",
        response: str = "",
        flags: Sequence[str] = (),
        signals: Sequence[Mapping[str, Any]] = (),
        latency_ms: int = 0,
        stage_ms: Mapping[str, int] | None = None,
        cache_hit: bool = False,
        error_code: str = "",
        tokens: int = 0,
    ) -> dict[str, Any]:
        """Build the entry, append it to the file, and return it (useful in tests)."""
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "request_id": self._ident(request_id),
            "user_id": user_id if isinstance(user_id, str) and _SAFE_ID.match(user_id) else "invalid",
            "outcome": self._ident(outcome),
            "prompt": self._redactor.redact(prompt, TEXT_LIMIT),
            "response_summary": self._redactor.redact(response, TEXT_LIMIT),
            "flags": [self._ident(f) for f in flags][:20],
            "signals": [
                {"name": self._ident(s.get("name", "")), "fired": bool(s.get("fired")),
                 "score": s.get("score") if isinstance(s.get("score"), (int, float)) else None,
                 "detail": self._redactor.redact(s.get("detail", ""), 80)}
                for s in signals
            ][:10],
            "latency_ms": int(latency_ms),
            "stage_ms": {self._ident(k): int(v) for k, v in (stage_ms or {}).items()},
            "cache_hit": bool(cache_hit),
            "error_code": self._ident(error_code),
            "tokens": int(tokens),
        }
        self._append(entry)
        return entry

    def _ident(self, value: object) -> str:
        """Identifier-like fields: redacted first (defence in depth), then reduced to safe characters."""
        return _code(self._redactor.redact(value, 80))

    def _append(self, entry: dict[str, Any]) -> None:
        if self._path is None:
            return
        line = json.dumps(entry, ensure_ascii=True, separators=(",", ":"))
        try:
            with self._lock:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
                self.written += 1
        except OSError:
            self.failed += 1


def _code(value: object) -> str:
    """Identifiers and flag names only: letters, digits and a few separators."""
    return re.sub(r"[^A-Za-z0-9_.:|,\[\]-]", "", str(value))[:80]
