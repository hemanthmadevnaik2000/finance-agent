"""Argument models for every tool.

These pydantic models are the single source for (a) the JSON schemas the LLM sees and
(b) runtime validation of what it sends back. None of them has a `user_id` field: the
model never chooses whose data to read; the executor takes the user from the request.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator

from ..contracts import Period, ParentCategory
from ..periods import parse_ym

SPEND_CATEGORIES = tuple(c.value for c in ParentCategory if c is not ParentCategory.INCOME)
SpendCategory = Literal[SPEND_CATEGORIES]  # type: ignore[valid-type]  # built from the enum at import


def _norm_category(v: Any) -> Any:
    return v.strip().upper().replace(" ", "_") if isinstance(v, str) else v


def _norm_period(v: Any) -> Any:
    return v.strip().lower().replace(" ", "_").replace("-", "_") if isinstance(v, str) else v


CategoryField = Annotated[SpendCategory, BeforeValidator(_norm_category)]
PeriodField = Annotated[Period, BeforeValidator(_norm_period)]

_PERIOD_HELP = "Time window: last_month, last_3_months, last_6_months or all."
_CATEGORY_HELP = "Parent spending category, e.g. FOOD or HOUSING."


class _Args(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)


# --- chart tools -------------------------------------------------------------
class TrendArgs(_Args):
    months: int = Field(6, ge=1, le=12, description="How many months to show, ending with the current month.")
    category_filter: CategoryField | None = Field(None, description="Only count this parent category. " + _CATEGORY_HELP)


class BreakdownArgs(_Args):
    period: PeriodField = Field("last_3_months", description=_PERIOD_HELP)
    top_n: int = Field(7, ge=1, le=8, description="Number of categories to show; the rest are grouped as Other.")


class IncomeExpenseArgs(_Args):
    months: int = Field(6, ge=1, le=12, description="How many months to show, ending with the current month.")
    show_net_line: bool = Field(True, description="Overlay the net savings line.")


class SubcategoriesArgs(_Args):
    parent_category: CategoryField = Field(..., description="Parent category to break down. " + _CATEGORY_HELP)
    period: PeriodField = Field("last_3_months", description=_PERIOD_HELP)
    top_n: int = Field(5, ge=1, le=10, description="Number of bars.")


# --- data tools --------------------------------------------------------------
class QueryArgs(_Args):
    period: PeriodField | None = Field(None, description=_PERIOD_HELP + " Leave empty and use start_month for a specific month.")
    start_month: str | None = Field(None, description="First month of a specific range, formatted YYYY-MM, e.g. 2025-03.")
    end_month: str | None = Field(None, description="Last month of the range (YYYY-MM). Omit for a single month.")
    category: CategoryField | None = Field(None, description="Only include this parent category. " + _CATEGORY_HELP)
    group_by: Literal["category", "subcategory", "merchant", "month", "none"] = Field(
        "category", description="How to group spending; 'none' returns one overall total.")
    agg: Literal["sum", "count", "mean"] = Field("sum", description="Total, number of transactions, or average amount.")
    sort: Literal["value", "key"] = Field("value", description="Order by the number, or by the group name/month.")
    descending: bool = True
    top_n: int = Field(10, ge=1, le=25, description="Maximum rows returned.")

    @field_validator("start_month", "end_month")
    @classmethod
    def _month(cls, v: str | None) -> str | None:
        if v is not None:
            parse_ym(v)  # raises ValueError with a generic message
        return v

    @model_validator(mode="after")
    def _window(self) -> "QueryArgs":
        if self.period and (self.start_month or self.end_month):
            raise ValueError("use either period or start_month/end_month, not both")
        if self.end_month and not self.start_month:
            raise ValueError("end_month needs start_month")
        if self.start_month and self.end_month and self.start_month > self.end_month:
            raise ValueError("start_month must not be after end_month")
        return self


class AvailabilityArgs(_Args):
    category: CategoryField | None = Field(None, description="Check one parent category only. " + _CATEGORY_HELP)


class SummaryArgs(_Args):
    period: PeriodField = Field("last_month", description=_PERIOD_HELP)


# --- JSON schema for the model ----------------------------------------------
def to_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """A flat, provider-friendly JSON schema: refs inlined, optional types simplified."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(i) for i in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            target = defs[node["$ref"].split("/")[-1]]
            return walk({**target, **{k: v for k, v in node.items() if k != "$ref"}})
        if "anyOf" in node:
            options = [o for o in node["anyOf"] if o.get("type") != "null"]
            if len(options) == 1:  # Optional[X] -> X
                rest = {k: v for k, v in node.items() if k != "anyOf"}
                return walk({**options[0], **rest})
        out = {}
        for k, v in node.items():
            if k == "title" and isinstance(v, str):
                continue
            if k == "default" and v is None:
                continue
            out[k] = walk(v)
        return out

    result = walk(schema)
    result.setdefault("properties", {})
    result.setdefault("required", [])
    return result
