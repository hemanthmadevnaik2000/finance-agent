"""Retry helper, keyword router and the deterministic answer writer (no LLM, no LangChain)."""

import json
from datetime import date

import pytest

from finance_agent.contracts import ToolResult
from finance_agent.errors import LLMRateLimited, LLMTimeout
from finance_agent.llm.retry import backoff_delay, call_with_retry
from finance_agent.llm.router import route
from finance_agent.narrate import CAVEAT_PARTIAL, compose, money, month_name
from finance_agent.tools import ToolContext, run_tool
from tests.helpers import Clock


# --- retry ------------------------------------------------------------------------
class Flaky:
    def __init__(self, failures, exc=LLMRateLimited("x")):
        self.failures, self.exc, self.calls = failures, exc, 0

    def __call__(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.exc
        return "ok"


def retry(fn, **kw):
    slept = []
    clock = Clock(0.0)
    opts = dict(attempts=3, base_s=0.5, is_retryable=lambda e: isinstance(e, LLMRateLimited),
                sleep=lambda s: (slept.append(s), clock.advance(s)), clock=clock, rng=lambda: 0.5)
    opts.update(kw)
    return call_with_retry(fn, **opts), slept


def test_succeeds_after_transient_failures_with_growing_waits():
    f = Flaky(2)
    out, slept = retry(f)
    assert out == "ok" and f.calls == 3
    assert len(slept) == 2 and slept[1] > slept[0] > 0


def test_gives_up_after_the_last_attempt_and_reraises():
    f = Flaky(10)
    with pytest.raises(LLMRateLimited):
        retry(f)
    assert f.calls == 3


def test_non_retryable_errors_are_not_retried():
    f = Flaky(10, exc=ValueError("bad"))
    with pytest.raises(ValueError):
        retry(f)
    assert f.calls == 1


def test_retry_after_hint_is_honored_but_capped():
    _, slept = retry(Flaky(1), retry_after=lambda e: 3.0)
    assert slept == [3.0]
    _, slept = retry(Flaky(1), retry_after=lambda e: 600.0, max_s=8.0)
    assert slept == [8.0]


def test_deadline_stops_retrying_instead_of_sleeping_past_it():
    clock = Clock(0.0)
    f = Flaky(10)
    with pytest.raises(LLMTimeout):
        call_with_retry(f, attempts=5, base_s=10.0, is_retryable=lambda e: True, deadline=5.0,
                        sleep=lambda s: clock.advance(s), clock=clock, rng=lambda: 0.5)
    assert f.calls == 1


def test_expired_deadline_means_no_call_at_all():
    f = Flaky(0)
    with pytest.raises(LLMTimeout):
        call_with_retry(f, attempts=3, base_s=0.1, is_retryable=lambda e: True, deadline=1.0, clock=lambda: 2.0)
    assert f.calls == 0


def test_backoff_is_exponential_jittered_and_bounded():
    assert backoff_delay(0, 1.0, 8.0, lambda: 0.0) == 0.5
    assert backoff_delay(0, 1.0, 8.0, lambda: 1.0) == 1.0
    assert backoff_delay(10, 1.0, 8.0, lambda: 1.0) == 8.0
    with pytest.raises(ValueError):
        call_with_retry(lambda: 1, attempts=0, base_s=1, is_retryable=lambda e: True)


# --- router ----------------------------------------------------------------------------
@pytest.mark.parametrize("prompt,intent,first_tool", [
    ("What did I spend the most on last month?", "breakdown", "plot_category_breakdown"),
    ("Show me my spending trend", "trend", "plot_monthly_spending_trend"),
    ("Am I saving money?", "saving", "plot_income_vs_expense"),
    ("Show me my food spending", "category", "plot_top_subcategories"),
    ("Give me a full financial report", "report", "get_financial_summary"),
    ("How much did I spend on travel in March 2025?", "month_lookup", "query_transactions"),
])
def test_assessment_queries_route_to_the_expected_tools(prompt, intent, first_tool):
    plan = route(prompt, top_category="HOUSING")
    assert plan.intent == intent and plan.calls[0].name == first_tool


def test_last_month_resolves_to_the_period_name_not_a_date():
    assert route("What did I spend the most on last month?").calls[0].args == {"period": "last_month"}


def test_month_and_year_become_a_range_argument():
    call = route("How much did I spend on travel in March 2025?").calls[0]
    assert call.args == {"start_month": "2025-03", "group_by": "none", "category": "TRAVEL"}


def test_month_without_year_means_the_latest_such_month():
    assert route("rent in June", today="2025-12-31").calls[0].args["start_month"] == "2025-06"
    assert route("rent in November", today="2025-03-10").calls[0].args["start_month"] == "2024-11"


def test_report_includes_all_four_charts_and_the_top_category():
    names = [c.name for c in route("full financial report", top_category="HOUSING").calls]
    assert {"plot_monthly_spending_trend", "plot_category_breakdown", "plot_income_vs_expense",
            "plot_top_subcategories"} <= set(names)
    assert "plot_top_subcategories" not in [c.name for c in route("full financial report").calls]


def test_category_trend_carries_the_filter():
    assert route("show my food spending trend").calls[0].args == {"months": 6, "category_filter": "FOOD"}


def test_unrelated_text_routes_to_nothing():
    assert route("hello there").calls == () and route("hello there").intent == "unknown"


def test_words_that_merely_contain_a_category_stem_do_not_match():
    assert route("my carpet and location").intent == "unknown"


def test_every_routed_call_validates_against_the_real_tool_schemas(a, store, tmp_path):
    ctx = ToolContext("usr_aaaaaaaa", a, date(2025, 12, 31), tmp_path, store.version)
    prompts = ["What did I spend the most on last month?", "Show me my spending trend", "Am I saving money?",
               "Show me my food spending", "Give me a full financial report",
               "How much did I spend on travel in March 2025?"]
    for p in prompts:
        for c in route(p, top_category="HOUSING").calls:
            res = run_tool(c.name, json.dumps(c.args), ctx)
            assert res.ok, (p, c, res.for_llm)


# --- narrate ------------------------------------------------------------------------------
@pytest.fixture()
def ctx(a, store, tmp_path):
    return ToolContext("usr_aaaaaaaa", a, date(2025, 12, 31), tmp_path, store.version)


def run(ctx, name, **args):
    return run_tool(name, json.dumps(args), ctx)


def test_money_and_month_formatting():
    assert money(1850) == "$1,850" and money(-300.4) == "-$300" and money(0.4) == "$0"
    assert month_name("2025-11") == "November 2025" and month_name("junk") == "junk"


def test_breakdown_text_uses_only_tool_numbers(ctx):
    r = run(ctx, "plot_category_breakdown", period="last_month")
    text = compose([r], charts=1)
    assert "November 2025" in text and "Housing" in text and "$1,000" in text
    assert "saved the chart" in text


def test_income_vs_expense_text_answers_yes_or_no(ctx):
    text = compose([run(ctx, "plot_income_vs_expense", months=6)])
    assert text.startswith(("Yes, you are saving", "No, you are spending", "You are breaking even"))
    assert CAVEAT_PARTIAL not in text        # "today" is the last day of December: nothing is in progress


def test_in_progress_month_adds_the_caveat(ctx):
    r = run(ctx, "plot_income_vs_expense", months=6)
    r.for_llm["month_in_progress"] = "2025-12"
    assert CAVEAT_PARTIAL in compose([r])


def test_query_text_for_single_total(ctx):
    text = compose([run(ctx, "query_transactions", start_month="2025-11", category="FOOD", group_by="none")])
    assert "$250" in text and "Food" in text


def test_empty_result_names_the_months_that_do_have_data(ctx):
    text = compose([run(ctx, "query_transactions", start_month="2025-03", category="TRAVEL", group_by="none")])
    assert text.startswith("I couldn't find any Travel spending in March 2025.")
    assert "November 2025" in text


def test_failed_tool_is_admitted_not_hidden(ctx):
    text = compose([ToolResult.error("query_transactions", "tool_failed")])
    assert "try again" in text
    both = compose([run(ctx, "plot_category_breakdown", period="last_month"), ToolResult.error("x", "tool_failed")])
    assert "couldn't complete part" in both


def test_unknown_or_malformed_results_never_raise():
    assert compose([ToolResult(tool="plot_category_breakdown", for_llm={"oops": 1})]).startswith("I couldn't find")
    assert compose([]).startswith("I couldn't find")
    assert compose([ToolResult(tool="mystery", for_llm={})]).startswith("I couldn't find")
