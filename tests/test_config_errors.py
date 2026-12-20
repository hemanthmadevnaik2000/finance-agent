import pytest

from finance_agent.config import Config, load_config
from finance_agent.contracts import PERIODS, Flag, build_payload
from finance_agent.errors import LLMUnavailable, PipelineError, UserNotFound


def test_defaults_are_valid():
    cfg = load_config({})
    assert cfg.today == "2025-12-31"
    assert cfg.mock_llm is False
    assert cfg.decision_models[0].startswith("nvidia/")


def test_env_overrides():
    cfg = load_config({"MOCK_LLM": "1", "AGENT_MODEL": "x/y:free", "DECISION_MODELS": "a/b, c/d"})
    assert cfg.mock_llm is True
    assert cfg.agent_model == "x/y:free"
    assert cfg.decision_models == ("a/b", "c/d")


def test_invalid_env_value_is_rejected_without_echoing_value():
    with pytest.raises(ValueError) as e:
        load_config({"MAX_GRAPH_STEPS": "abc"})
    assert "abc" not in str(e.value)


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        Config(max_charts=0)
    with pytest.raises(ValueError):
        Config(jailbreak_threshold=1.5)


def test_api_key_is_not_part_of_config():
    cfg = load_config({"OPENROUTER_API_KEY": "sk-or-v1-secret"})
    assert "sk-or-v1-secret" not in repr(cfg)


def test_errors_expose_only_generic_text():
    err = UserNotFound("internal detail with row 42")
    assert err.code == "user_not_found"
    assert "row 42" not in err.public_message
    assert isinstance(LLMUnavailable(), PipelineError) and LLMUnavailable.retryable


def test_payload_shape_matches_spec():
    p = build_payload(user_name="X", response="ok", guardrail_flags=[Flag.OFF_SCOPE])
    assert set(p) == {
        "user_name", "response", "data_summary", "visualizations",
        "cache_hit", "latency_ms", "guardrail_flags",
    }
    assert "all" in PERIODS and len(PERIODS) == 4
