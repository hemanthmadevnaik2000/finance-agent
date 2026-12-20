"""Typed, immutable configuration. Leaf module: imports nothing from this package.

Model names come from the environment (or a local `.env`): AGENT_MODEL, FALLBACK_MODEL and
DECISION_MODELS (comma separated, tried in order). The constants below are only the defaults used
when a variable is unset. Nothing else in the code names a model.

Secrets are never stored here. Only the *name* of the env var that holds the
OpenRouter key is kept; code reads the key at the point of use.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------
# Switch models here (chosen from OpenRouter's list of models that support
# tool calling; see AGENT_PLAN.md section 2).
# --------------------------------------------------------------------------
AGENT_MODEL = "z-ai/glm-5.3:free"  # free, tool calling + structured output (OpenRouter list, 2026-12-20)
FALLBACK_MODEL = "google/gemma-4-31b-it:free"  # different provider, so one outage does not take out both
# --------------------------------------------------------------------------

DEFAULT_DECISION_MODELS = (
    "nvidia/nemotron-3.5-decision-8b",
    "microsoft/microsoft-decision-1.1",
    "google/gemini-decision-2",
)


def load_dotenv(path: str | Path = ".env") -> list[str]:
    """Read KEY=VALUE lines from a local .env into os.environ. Real environment variables win.

    No third-party package: the format is just comments, blank lines and KEY=VALUE (quotes optional).
    Returns the names it set (never the values). A missing or unreadable file is not an error.
    """
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except OSError:
        return []
    applied: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip().removeprefix("export ").strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and value and key not in os.environ:
            os.environ[key] = value
            applied.append(key)
    return applied


def _bool(v: str | None, default: bool) -> bool:
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


def _num(env: Mapping[str, str], key: str, default, cast):
    raw = env.get(key)
    if raw is None or raw == "":
        return default
    try:
        return cast(raw)
    except ValueError as e:
        raise ValueError(f"Invalid value for {key}") from e


@dataclass(frozen=True)
class Config:
    # --- data / paths -------------------------------------------------------
    data_path: Path = Path("assessment_transaction_data (1).xlsx")
    data_sheet: str = "Transactions"
    output_dir: Path = Path("output")
    audit_log_path: Path = Path("logs/audit.jsonl")
    today: str = "2025-12-31"  # "last month" means 2025-11

    # --- LLM ----------------------------------------------------------------
    agent_model: str = AGENT_MODEL
    fallback_model: str = FALLBACK_MODEL
    mock_llm: bool = False
    api_key_env: str = "OPENROUTER_API_KEY"  # name only, never the key
    llm_max_attempts: int = 3
    llm_call_timeout_s: float = 20.0  # one HTTP call; retries and fallback share request_deadline_s
    llm_backoff_base_s: float = 0.5
    request_deadline_s: float = 45.0
    breaker_fail_threshold: int = 5
    breaker_reset_s: float = 30.0

    # --- agent --------------------------------------------------------------
    max_prompt_chars: int = 2000
    max_graph_steps: int = 4
    max_charts: int = 4

    # --- cache / memory (spec: profile, query_history, viz_state) -----------
    profile_ttl_s: int = 900
    history_ttl_s: int = 1800
    history_max_turns: int = 6
    cache_max_users: int = 1000

    # --- guardrails (thresholds are starting values, tuned on the eval set) -
    jailbreak_model_dir: Path = Path("models/jbdetector")
    jailbreak_threshold: float = 0.2  # highest benign score on the eval set was 0.174
    decision_models: tuple[str, ...] = DEFAULT_DECISION_MODELS
    decision_timeout_s: float = 20.0
    scope_min: float = 0.5
    injection_max: float = 0.5
    other_user_max: float = 0.5

    # --- operational --------------------------------------------------------
    max_input_tokens: int = 6000
    max_output_tokens: int = 800
    per_user_rpm: int = 20
    daily_token_cap: int = 200_000

    def __post_init__(self) -> None:
        positive = (
            "llm_max_attempts", "llm_call_timeout_s", "request_deadline_s", "max_prompt_chars", "max_graph_steps",
            "max_charts", "profile_ttl_s", "history_ttl_s", "history_max_turns",
            "cache_max_users", "max_input_tokens", "max_output_tokens",
            "per_user_rpm", "daily_token_cap", "decision_timeout_s",
        )
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0")
        for name in ("jailbreak_threshold", "scope_min", "injection_max", "other_user_max"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be within [0, 1]")


def load_config(env: Mapping[str, str] | None = None) -> Config:
    """Build a Config from environment variables (defaults when unset).

    With no argument it also reads a local `.env` first (see `.env.example`). An explicit mapping is
    used as given, so tests never depend on a developer's `.env`.
    """
    if env is None:
        load_dotenv()
        env = os.environ
    d = Config()
    models_raw = env.get("DECISION_MODELS", "")
    decision_models = tuple(m.strip() for m in models_raw.split(",") if m.strip()) or d.decision_models
    return Config(
        data_path=Path(env.get("DATA_PATH", str(d.data_path))),
        data_sheet=env.get("DATA_SHEET", d.data_sheet),
        output_dir=Path(env.get("OUTPUT_DIR", str(d.output_dir))),
        audit_log_path=Path(env.get("AUDIT_LOG_PATH", str(d.audit_log_path))),
        today=env.get("TODAY", d.today),
        agent_model=env.get("AGENT_MODEL", d.agent_model),
        fallback_model=env.get("FALLBACK_MODEL", d.fallback_model),
        mock_llm=_bool(env.get("MOCK_LLM"), d.mock_llm),
        request_deadline_s=_num(env, "REQUEST_DEADLINE_S", d.request_deadline_s, float),
        max_prompt_chars=_num(env, "MAX_PROMPT_CHARS", d.max_prompt_chars, int),
        max_graph_steps=_num(env, "MAX_GRAPH_STEPS", d.max_graph_steps, int),
        profile_ttl_s=_num(env, "PROFILE_TTL_S", d.profile_ttl_s, int),
        history_ttl_s=_num(env, "HISTORY_TTL_S", d.history_ttl_s, int),
        jailbreak_model_dir=Path(env.get("JAILBREAK_MODEL_DIR", str(d.jailbreak_model_dir))),
        jailbreak_threshold=_num(env, "JAILBREAK_THRESHOLD", d.jailbreak_threshold, float),
        decision_models=decision_models,
    )
