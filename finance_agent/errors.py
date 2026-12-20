"""Error taxonomy. Leaf module: imports nothing from this package.

Every failure the pipeline can anticipate is a PipelineError with:
  * code            stable machine-readable identifier
  * public_message  generic text that is safe to show a user (no PII, no internals)
  * retryable       whether a retry could plausibly succeed
  * detail          internal-only text for logs (must not contain PII)

The pipeline boundary turns any exception into a structured result using only
`code` and `public_message`; the traceback never leaves the process.
"""

from __future__ import annotations


class PipelineError(Exception):
    code = "internal_error"
    public_message = "Something went wrong while processing your request. Please try again."
    retryable = False

    def __init__(self, detail: str = "") -> None:
        super().__init__(detail)
        self.detail = detail


# --- data / user -----------------------------------------------------------
class UserNotFound(PipelineError):
    code = "user_not_found"
    public_message = "We could not find an account for this request."


class DataError(PipelineError):
    code = "data_error"
    public_message = "The transaction data could not be read."


class IsolationViolation(PipelineError):
    """Raised when an operation is handed rows that belong to more than one user."""

    code = "isolation_violation"
    public_message = "We could not complete this request."


# --- LLM -------------------------------------------------------------------
class LLMError(PipelineError):
    code = "llm_error"
    public_message = "The assistant is temporarily unavailable. Please try again shortly."


class LLMUnavailable(LLMError):
    code = "llm_unavailable"
    retryable = True


class LLMTimeout(LLMError):
    code = "llm_timeout"
    retryable = True


class LLMRateLimited(LLMError):
    code = "llm_rate_limited"
    retryable = True


class LLMMalformedOutput(LLMError):
    code = "llm_malformed_output"
    retryable = True


# --- tools -----------------------------------------------------------------
class ToolError(PipelineError):
    code = "tool_error"
    public_message = "We could not complete part of your request."


class ToolArgError(ToolError):
    code = "tool_invalid_arguments"
    retryable = True


class ChartRenderError(ToolError):
    code = "chart_render_failed"


# --- guardrails / ops ------------------------------------------------------
class GuardrailUnavailable(PipelineError):
    """A guardrail dependency (model, remote service) failed; callers degrade, not crash."""

    code = "guardrail_unavailable"
    retryable = True


class RateLimited(PipelineError):
    code = "rate_limited"
    public_message = "You are sending requests too quickly. Please wait a moment."
    retryable = True


class BudgetExceeded(PipelineError):
    code = "budget_exceeded"
    public_message = "The usage limit for this account has been reached."


class RequestTimeout(PipelineError):
    code = "request_timeout"
    public_message = "The request took too long. Please try again."
    retryable = True


# --- cache -----------------------------------------------------------------
class CacheError(PipelineError):
    code = "cache_error"
