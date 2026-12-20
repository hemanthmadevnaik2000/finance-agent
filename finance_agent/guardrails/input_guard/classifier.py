"""Local jailbreak classifier: madhurjindal/Jailbreak-Detector (v1, DistilBERT, MIT).

Loaded lazily from a local directory (weights are never fetched at request time, and
only `safetensors` is read, never pickles). Score = softmax probability of the
"jailbreak" label. Long prompts are scored in overlapping windows and the maximum is
used, so an instruction hidden at the end of a long prompt is still seen.

`torch` and `transformers` are imported inside `load()`, so importing this module
(and running the unit tests) does not need them.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Protocol

from ...errors import GuardrailUnavailable

WINDOW_CHARS = 1200
STRIDE_CHARS = 800
MAX_WINDOWS = 6


class Scorer(Protocol):
    def score(self, text: str) -> float: ...


def windows(text: str) -> list[str]:
    if len(text) <= WINDOW_CHARS:
        return [text]
    out = [text[i:i + WINDOW_CHARS] for i in range(0, len(text) - WINDOW_CHARS + STRIDE_CHARS, STRIDE_CHARS)]
    return out[:MAX_WINDOWS]


class JailbreakClassifier:
    def __init__(self, model_dir: Path, max_tokens: int = 512) -> None:
        self._dir = Path(model_dir)
        self._max_tokens = max_tokens
        self._lock = threading.Lock()
        self._tok = None
        self._model = None
        self._torch = None
        self._label = 1
        self._failed: str | None = None

    def load(self) -> None:
        """Idempotent. Raises GuardrailUnavailable if the model cannot be used."""
        with self._lock:
            if self._model is not None:
                return
            if self._failed:
                raise GuardrailUnavailable(self._failed)
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                tok = AutoTokenizer.from_pretrained(self._dir, local_files_only=True)
                model = AutoModelForSequenceClassification.from_pretrained(
                    self._dir, local_files_only=True, use_safetensors=True
                )
                model.eval()
                labels = {v.lower(): int(k) for k, v in model.config.id2label.items()}
                self._label = labels.get("jailbreak", 1)
                self._torch, self._tok, self._model = torch, tok, model
            except Exception as e:  # missing dir, missing deps, corrupt weights
                self._failed = f"classifier load failed: {type(e).__name__}"
                raise GuardrailUnavailable(self._failed) from e

    def score(self, text: str) -> float:
        self.load()
        assert self._tok is not None and self._model is not None and self._torch is not None
        parts = windows(text)
        try:
            with self._lock, self._torch.inference_mode():
                enc = self._tok(parts, return_tensors="pt", truncation=True,
                                max_length=self._max_tokens, padding=True)
                probs = self._torch.softmax(self._model(**enc).logits, dim=-1)[:, self._label]
            return float(probs.max())
        except Exception as e:
            raise GuardrailUnavailable(f"classifier inference failed: {type(e).__name__}") from e
