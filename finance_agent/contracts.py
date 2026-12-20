"""Shared data shapes. Leaf module: imports nothing from this package.

Components depend on these contracts instead of on each other, which is what
keeps data, tools, cache, llm and guardrails independent. Everything here is a
plain dataclass / TypedDict / enum with no behaviour beyond small constructors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, NotRequired, TypedDict, get_args

if TYPE_CHECKING:  # keep pandas out of the import path of lightweight consumers
    import pandas as pd

# --- domain vocabulary -----------------------------------------------------
Period = Literal["last_month", "last_3_months", "last_6_months", "all"]
PERIODS: tuple[str, ...] = get_args(Period)


class ParentCategory(StrEnum):
    EDUCATION = "EDUCATION"
    ENTERTAINMENT = "ENTERTAINMENT"
    FINANCE = "FINANCE"
    FOOD = "FOOD"
    HEALTH = "HEALTH"
    HOUSING = "HOUSING"
    INCOME = "INCOME"  # excluded from spend
    PETS = "PETS"
    SHOPPING = "SHOPPING"
    TRANSPORT = "TRANSPORT"
    TRAVEL = "TRAVEL"


class Flag(StrEnum):
    """Values that may appear in `guardrail_flags`."""

    INPUT_TRUNCATED = "input_truncated"
    INJECTION_DETECTED = "injection_detected"
    OFF_SCOPE = "off_scope"
    CROSS_USER_REFUSED = "cross_user_refused"
    USER_ID_OVERRIDDEN = "user_id_overridden"  # the model passed a user_id; it was ignored
    DECISION_MODEL_UNAVAILABLE = "decision_model_unavailable"
    CLASSIFIER_UNAVAILABLE = "classifier_unavailable"
    LLM_UNAVAILABLE = "llm_unavailable"
    FALLBACK_ROUTER = "fallback_router"
    STEP_BUDGET_EXHAUSTED = "step_budget_exhausted"
    TOOL_ERROR = "tool_error"
    UNGROUNDED_REMOVED = "ungrounded_removed"
    LEAK_BLOCKED = "leak_blocked"
    OUTPUT_SANITIZED = "output_sanitized"
    TOXICITY_FILTERED = "toxicity_filtered"
    LOW_CONFIDENCE = "low_confidence"
    TOKEN_BUDGET_TRIMMED = "token_budget_trimmed"
    RATE_LIMITED = "rate_limited"
    TIMEOUT = "timeout"
    INVALID_USER = "invalid_user"
    TEMPLATE_USED = "template_used"
    ADVICE_CAVEAT = "advice_caveat"
    INTERNAL_ERROR = "internal_error"
    MALFORMED_LLM_OUTPUT = "malformed_llm_output"


# --- per-user data ---------------------------------------------------------
@dataclass(frozen=True)
class UserProfile:
    """Spec: name, date range, top categories, average monthly spend."""

    user_id: str
    name: str
    date_min: str  # ISO date
    date_max: str
    top_categories: tuple[tuple[str, float], ...]  # (parent_category, total spend)
    avg_monthly_spend: float
    months_with_data: tuple[str, ...]  # "YYYY-MM"
    categories: tuple[str, ...]
    watermark: tuple[int, str]  # (row_count, max_date) for staleness checks


@dataclass(frozen=True)
class UserContext:
    """Everything one request may see: this user's rows and profile, nothing else."""

    user_id: str
    df: "pd.DataFrame"
    profile: UserProfile

    @property
    def name(self) -> str:
        return self.profile.name


# --- analysis results (produced by ops, consumed by tools and charts) ------
class MonthValue(NamedTuple):
    month: str  # "YYYY-MM"
    value: float


class GroupValue(NamedTuple):
    key: str
    value: float
    count: int


class IncomeExpenseRow(NamedTuple):
    month: str
    income: float
    expense: float
    net: float


@dataclass(frozen=True)
class PiiValues:
    """Dataset values that count as PII (spec: user_name, merchant_name); used for redaction."""

    names: frozenset[str] = frozenset()
    merchants: frozenset[str] = frozenset()


# --- cache values ----------------------------------------------------------
@dataclass(frozen=True)
class HistoryEntry:
    """Spec: (prompt, operation, result_summary), used as few-shot examples."""

    prompt: str
    operation: str  # e.g. "plot_category_breakdown(period=2025-11)"
    result_summary: str
    ts: float = 0.0


@dataclass(frozen=True)
class VizState:
    """Spec: last chart type, axes, filters."""

    chart_type: str
    tool: str
    args: dict[str, Any]
    path: str = ""


# --- tools -----------------------------------------------------------------
@dataclass
class ToolResult:
    tool: str
    ok: bool = True
    empty: bool = False
    for_llm: dict[str, Any] = field(default_factory=dict)  # small stats only
    chart_paths: list[str] = field(default_factory=list)
    suggest_periods: list[str] = field(default_factory=list)  # when empty
    error_code: str = ""
    flags: list[str] = field(default_factory=list)  # guardrail-style flags raised by the tool layer
    internal: str = ""  # exception type etc. for logs only; never sent to the LLM or the user

    @classmethod
    def error(cls, tool: str, code: str) -> "ToolResult":
        return cls(tool=tool, ok=False, error_code=code, for_llm={"error": code})

    @classmethod
    def no_data(cls, tool: str, suggest_periods: list[str]) -> "ToolResult":
        return cls(
            tool=tool,
            empty=True,
            suggest_periods=suggest_periods,
            for_llm={"empty": True, "periods_with_data": suggest_periods},
        )


# --- guardrails ------------------------------------------------------------
@dataclass(frozen=True)
class GuardVerdict:
    blocked: bool = False
    flags: tuple[str, ...] = ()
    reason_code: str = ""  # internal reason, never shown verbatim to the user
    refusal_text: str = ""  # canned, safe text when blocked


@dataclass(frozen=True)
class OutputVerdict:
    """What the output guard decided about a drafted answer."""

    action: Literal["pass", "repair", "template"] = "pass"
    text: str = ""  # the (possibly sanitized) answer to use when action == "pass"
    flags: tuple[str, ...] = ()
    offending: tuple[str, ...] = ()  # figures/entities that could not be grounded (for the repair message)


# --- result ----------------------------------------------------------------
class ResultPayload(TypedDict):
    user_name: str | None
    response: str
    data_summary: dict[str, Any]
    visualizations: list[str]
    cache_hit: bool
    latency_ms: int
    guardrail_flags: list[str]
    error: NotRequired[dict[str, str]]  # only on failures: {"code": ..., "message": ...}


def build_payload(
    *,
    user_name: str | None,
    response: str,
    data_summary: dict[str, Any] | None = None,
    visualizations: list[str] | None = None,
    cache_hit: bool = False,
    latency_ms: int = 0,
    guardrail_flags: list[str] | None = None,
    error: dict[str, str] | None = None,
) -> ResultPayload:
    """The single place where the result shape (spec) is assembled."""
    payload = ResultPayload(
        user_name=user_name,
        response=response,
        data_summary=data_summary or {},
        visualizations=visualizations or [],
        cache_hit=cache_hit,
        latency_ms=latency_ms,
        guardrail_flags=guardrail_flags or [],
    )
    if error:
        payload["error"] = error
    return payload
