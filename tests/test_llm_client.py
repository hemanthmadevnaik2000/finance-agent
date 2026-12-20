"""AgentLLM: retry, fallback model, circuit breaker, deadline, and the lazy OpenRouter model (no network)."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from finance_agent.config import Config
from finance_agent.errors import LLMTimeout, LLMUnavailable
from finance_agent.llm import AgentLLM, FakeToolCallingModel, ScriptedModel, build_agent_llm
from finance_agent.llm.client import _LazyOpenRouter, is_retryable, retry_after_s
from finance_agent.resilience import BreakerSet
from tests.helpers import Clock

MSGS = [HumanMessage("hi")]
OK = AIMessage(content="fine")


class HttpError(Exception):
    def __init__(self, status, headers=None):
        super().__init__(f"http {status}")
        self.status_code, self.headers = status, headers or {}


def llm(*models, attempts=3, clock=None, breakers=None):
    clock = clock or Clock(0.0)
    return AgentLLM(list(models), attempts=attempts, base_s=0.01, breakers=breakers or BreakerSet(2, 30.0, clock=clock),
                    sleep=lambda s: clock.advance(s), clock=clock, rng=lambda: 0.5), clock


def test_returns_first_models_answer_and_its_name():
    res, _ = llm(("a", ScriptedModel([OK])), ("b", ScriptedModel([AIMessage(content="b")])))
    out = res.invoke(MSGS)
    assert out.model == "a" and out.message.content == "fine"


def test_rate_limit_is_retried_then_succeeds():
    m = ScriptedModel([HttpError(429), HttpError(503), OK])
    out = llm(("a", m))[0].invoke(MSGS)
    assert out.message.content == "fine" and m.calls == 3


def test_retry_after_header_is_read():
    assert retry_after_s(HttpError(429, {"retry-after": "7"})) == 7.0
    assert retry_after_s(HttpError(429, {"retry-after": "soon"})) is None
    assert retry_after_s(ValueError("x")) is None


def test_falls_back_to_second_model_when_first_keeps_failing():
    a, b = ScriptedModel([HttpError(503)]), ScriptedModel([OK])
    out = llm(("a", a), ("b", b))[0].invoke(MSGS)
    assert out.model == "b" and a.calls == 3 and b.calls == 1


@pytest.mark.parametrize("status", [400, 401, 402, 403, 422])
def test_client_errors_are_not_retried_but_the_fallback_is_tried(status):
    a, b = ScriptedModel([HttpError(status)]), ScriptedModel([OK])
    out = llm(("a", a), ("b", b))[0].invoke(MSGS)
    assert out.model == "b" and a.calls == 1


def test_empty_reply_counts_as_malformed_and_is_retried():
    m = ScriptedModel([AIMessage(content=""), AIMessage(content="  "), OK])
    assert llm(("a", m))[0].invoke(MSGS).message.content == "fine" and m.calls == 3


def test_tool_call_only_reply_is_valid():
    call = AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": "1", "type": "tool_call"}])
    assert llm(("a", ScriptedModel([call])))[0].invoke(MSGS).message.tool_calls == call.tool_calls


def test_all_models_down_raises_unavailable_without_leaking_detail():
    with pytest.raises(LLMUnavailable) as e:
        llm(("a", ScriptedModel([HttpError(503)])), ("b", ScriptedModel([RuntimeError("secret body")])))[0].invoke(MSGS)
    assert "secret" not in str(e.value)


def test_breaker_opens_and_skips_the_failing_model():
    a, b = ScriptedModel([HttpError(503)]), ScriptedModel([OK])
    client, clock = llm(("a", a), ("b", b), attempts=1)
    client.invoke(MSGS); client.invoke(MSGS)          # two failures open a's breaker (threshold 2)
    calls = a.calls
    client.invoke(MSGS)
    assert a.calls == calls                            # skipped
    clock.advance(31)
    client.invoke(MSGS)
    assert a.calls == calls + 1                        # half-open trial


def test_deadline_stops_everything():
    client, clock = llm(("a", ScriptedModel([HttpError(503)])), ("b", ScriptedModel([OK])))
    with pytest.raises(LLMTimeout):
        client.invoke(MSGS, deadline=clock() - 1)


def test_fake_model_round_trip_uses_tools_then_answers():
    from langchain_core.messages import SystemMessage, ToolMessage

    from finance_agent.contracts import ToolResult
    from finance_agent.narrate import encode_tool_result

    fake = FakeToolCallingModel()
    sys_ = SystemMessage("Today's date is 2025-12-31. top_category=HOUSING")
    q = HumanMessage("<user_question>\nShow me my spending trend\n</user_question>")
    first = fake.invoke([sys_, q])
    assert [c["name"] for c in first.tool_calls] == ["plot_monthly_spending_trend"]
    result = ToolResult(tool="get_financial_summary", for_llm={
        "period_label": "Sep-Nov 2025", "income": 100, "spend": 40, "net": 60, "savings_rate_pct": 60.0,
        "top_category": "FOOD"})
    final = fake.invoke([sys_, q, first, ToolMessage(encode_tool_result(result), tool_call_id="mock_0",
                                                     name="get_financial_summary")])
    assert "$100" in final.content and not final.tool_calls


def test_builder_uses_mock_when_configured_and_real_names_otherwise():
    assert build_agent_llm(Config(mock_llm=True), [])._models[0][0] == "mock"
    names = [n for n, _ in build_agent_llm(Config(agent_model="x/a", fallback_model="y/b"), [])._models]
    assert names == ["x/a", "y/b"]
    assert [n for n, _ in build_agent_llm(Config(agent_model="x/a", fallback_model="x/a"), [])._models] == ["x/a"]


def test_missing_api_key_is_unavailable_not_a_crash(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(LLMUnavailable):
        _LazyOpenRouter("x/a", Config(), []).invoke(MSGS)


def test_retryable_classification():
    assert is_retryable(HttpError(429)) and is_retryable(HttpError(503)) and not is_retryable(HttpError(401))
    assert is_retryable(TimeoutError()) and not is_retryable(ValueError())
