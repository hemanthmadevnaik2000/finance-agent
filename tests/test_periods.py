from datetime import date

import pytest

from finance_agent.periods import (
    MonthRange, add_months, explicit, is_partial, lookback, month_end, parse_ym, resolve_period,
)

TODAY = date(2025, 12, 31)


def test_last_month_is_november_2025():
    r = resolve_period("last_month", TODAY)
    assert (r.start, r.end) == ("2025-11", "2025-11")


@pytest.mark.parametrize(
    "period,start", [("last_3_months", "2025-09"), ("last_6_months", "2025-06")]
)
def test_relative_periods_end_at_previous_month(period, start):
    r = resolve_period(period, TODAY)
    assert (r.start, r.end) == (start, "2025-11")


def test_all_uses_data_bounds_and_requires_them():
    r = resolve_period("all", TODAY, "2025-05", "2025-12")
    assert len(r) == 8
    with pytest.raises(ValueError):
        resolve_period("all", TODAY)


def test_unknown_period_rejected():
    with pytest.raises(ValueError):
        resolve_period("last_year", TODAY)


def test_lookback_ends_at_current_month():
    r = lookback(6, TODAY)
    assert (r.start, r.end) == ("2025-07", "2025-12")
    assert lookback(1, TODAY).months() == ["2025-12"]


@pytest.mark.parametrize("n", [0, -1, 25])
def test_lookback_bounds(n):
    with pytest.raises(ValueError):
        lookback(n, TODAY)


def test_month_arithmetic_crosses_years():
    assert add_months("2025-01", -1) == "2024-12"
    assert add_months("2025-11", 3) == "2026-02"
    assert month_end("2024-02") == date(2024, 2, 29)


def test_partial_month():
    assert is_partial("2025-12", date(2025, 12, 15)) is True
    assert is_partial("2025-12", date(2025, 12, 31)) is False
    assert is_partial("2025-11", date(2025, 12, 15)) is False


@pytest.mark.parametrize("bad", ["2025-13", "2025-1", "25-01", "", "2025/01", None, "2025-01-01"])
def test_invalid_month_text_rejected(bad):
    with pytest.raises(ValueError):
        parse_ym(bad)


def test_range_validation_and_helpers():
    with pytest.raises(ValueError):
        MonthRange("2025-05", "2025-04")
    r = explicit("2025-03")
    assert r.months() == ["2025-03"] and "2025-03" in r and r.label == "2025-03"
    assert explicit("2025-01", "2025-03").label == "2025-01 to 2025-03"
