import pytest

from finance_agent.resilience import CLOSED, HALF_OPEN, OPEN, BreakerSet, CircuitBreaker
from tests.helpers import Clock


def make(threshold=3, reset=10.0):
    clock = Clock()
    return CircuitBreaker(threshold, reset, clock=clock), clock


def test_starts_closed_and_allows():
    b, _ = make()
    assert b.state == CLOSED and b.allow()


def test_opens_after_consecutive_failures_and_blocks_calls():
    b, _ = make(3)
    for _ in range(3):
        b.record_failure()
    assert b.state == OPEN
    assert not b.allow()


def test_success_resets_the_failure_count():
    b, _ = make(3)
    b.record_failure(); b.record_failure(); b.record_success()
    b.record_failure(); b.record_failure()
    assert b.state == CLOSED


def test_half_open_allows_a_single_trial_after_the_reset_time():
    b, clock = make(1, 10.0)
    b.record_failure()
    assert not b.allow()
    clock.advance(10.0)
    assert b.state == HALF_OPEN
    assert b.allow()          # the trial
    assert not b.allow()      # no second call while the trial is in flight


def test_trial_success_closes_and_trial_failure_reopens():
    b, clock = make(1, 10.0)
    b.record_failure()
    clock.advance(10.0)
    assert b.allow()
    b.record_success()
    assert b.state == CLOSED

    b.record_failure()
    clock.advance(10.0)
    assert b.allow()
    b.record_failure()
    assert b.state == OPEN
    assert not b.allow()


def test_invalid_settings_rejected():
    with pytest.raises(ValueError):
        CircuitBreaker(0, 1.0)
    with pytest.raises(ValueError):
        CircuitBreaker(1, 0)


def test_breaker_set_isolates_keys():
    bs = BreakerSet(1, 10.0, clock=Clock())
    bs.get("a").record_failure()
    assert not bs.get("a").allow()
    assert bs.get("b").allow()
    assert bs.get("a") is bs.get("a")
