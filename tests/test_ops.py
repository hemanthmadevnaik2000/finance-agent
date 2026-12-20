from datetime import date

import pandas as pd
import pytest

from finance_agent import ops
from finance_agent.contracts import GroupValue, IncomeExpenseRow, MonthValue
from finance_agent.errors import IsolationViolation
from finance_agent.periods import MonthRange, lookback, resolve_period

TODAY = date(2025, 12, 31)
NOV = resolve_period("last_month", TODAY)


def test_isolation_guard_rejects_mixed_users(raw):
    from finance_agent.data import prepare_frame

    mixed, _ = prepare_frame(raw)  # both users
    for call in (
        lambda: ops.aggregate(mixed),
        lambda: ops.monthly_spend(mixed, NOV),
        lambda: ops.category_breakdown(mixed, NOV),
        lambda: ops.income_vs_expense(mixed, NOV),
        lambda: ops.periods_with_data(mixed),
        lambda: ops.summary(mixed, NOV),
    ):
        with pytest.raises(IsolationViolation):
            call()


def test_user_b_rows_never_affect_user_a(a):
    items, total = ops.category_breakdown(a, NOV)
    assert total == 1550  # 1000 + 200 + 50 + 300 ; B's 777 is excluded


def test_category_breakdown_nov(a):
    items, total = ops.category_breakdown(a, NOV)
    assert [(g.key, g.value) for g in items] == [("HOUSING", 1000), ("TRAVEL", 300), ("FOOD", 250)]
    assert total == 1550


def test_breakdown_groups_rest_as_other(a):
    items, total = ops.category_breakdown(a, NOV, top_n=2)
    assert [(g.key, g.value, g.count) for g in items] == [("HOUSING", 1000, 1), ("TRAVEL", 300, 1), ("Other", 250, 2)]
    assert sum(g.value for g in items) == total


def test_income_never_counts_as_spend(a):
    everything = ops.category_breakdown(a, MonthRange("2025-09", "2025-12"))[0]
    assert "INCOME" not in {g.key for g in everything}


def test_monthly_spend_zero_fills(a):
    r = MonthRange("2025-08", "2025-12")
    assert ops.monthly_spend(a, r) == [
        MonthValue("2025-08", 0), MonthValue("2025-09", 1000), MonthValue("2025-10", 1000),
        MonthValue("2025-11", 1550), MonthValue("2025-12", 120),
    ]
    assert [p.value for p in ops.monthly_spend(a, r, category="FOOD")] == [0, 0, 0, 250, 120]


def test_rolling_average_uses_history_and_none_until_full_window(a):
    # data starts 2025-09; spend Sep..Dec = 1000, 1000, 1550, 120
    assert ops.rolling_average(a, MonthRange("2025-10", "2025-12")) == [None, 1183.33, 890.0]
    # window starting before the data: pre-data months are None, no phantom zeros
    assert ops.rolling_average(a, MonthRange("2025-07", "2025-11")) == [None, None, None, None, 1183.33]


def test_income_vs_expense(a):
    rows = ops.income_vs_expense(a, lookback(3, TODAY))  # Oct, Nov, Dec
    assert rows == [
        IncomeExpenseRow("2025-10", 3000, 1000, 2000),
        IncomeExpenseRow("2025-11", 0, 1550, -1550),
        IncomeExpenseRow("2025-12", 0, 120, -120),
    ]


def test_top_subcategories(a):
    got = ops.top_subcategories(a, "FOOD", MonthRange("2025-09", "2025-12"), top_n=5)
    assert got == [GroupValue("GROCERIES", 320, 2), GroupValue("RESTAURANT", 50, 1)]
    assert ops.top_subcategories(a, "FOOD", MonthRange("2025-09", "2025-12"), top_n=1)[0].key == "GROCERIES"


def test_empty_results_and_period_suggestions(a):
    march = MonthRange("2025-03", "2025-03")
    assert ops.aggregate(a, rng=march, category="TRAVEL", by="category") == []
    assert ops.category_breakdown(a, march) == ([], 0)
    assert ops.periods_with_data(a, "TRAVEL") == ["2025-11"]
    assert ops.periods_with_data(a, "PETS") == []


@pytest.mark.parametrize("agg,expected", [("sum", 1550), ("count", 4), ("mean", 387.5)])  # Nov: 4 spend rows
def test_aggregate_functions(a, agg, expected):
    (row,) = ops.aggregate(a, rng=NOV, agg=agg)
    assert row.value == expected


def test_aggregate_sorting_and_merchants(a):
    by_merchant = ops.aggregate(a, rng=MonthRange("2025-09", "2025-12"), by="merchant")
    assert by_merchant[0] == GroupValue("Landlord Co", 3000, 3)
    asc = ops.aggregate(a, rng=NOV, by="category", descending=False)
    assert [g.key for g in asc] == ["FOOD", "TRAVEL", "HOUSING"]
    by_month = ops.aggregate(a, by="month", sort="key", descending=False)
    assert [g.key for g in by_month] == ["2025-09", "2025-10", "2025-11", "2025-12"]


def test_summary(a):
    s = ops.summary(a, MonthRange("2025-10", "2025-12"))
    assert (s["income"], s["spend"], s["net"]) == (3000, 2670, 330)
    assert s["savings_rate_pct"] == 11.0 and s["top_category"] == "HOUSING"
    assert ops.summary(a, NOV)["savings_rate_pct"] is None  # no income that month


# --- real data: cross-check against an independent pandas computation ----------
@pytest.mark.parametrize("uid", ["usr_a1b2c3d4", "usr_e5f6g7h8", "usr_i9j0k1l2"])
def test_real_november_breakdown_matches_independent_calc(real_store, uid):
    df = real_store.user_frame(uid)
    items, total = ops.category_breakdown(df, NOV, top_n=20)
    nov = df[(df.transaction_date >= "2025-11-01") & (df.transaction_date < "2025-12-01")]
    nov = nov[~nov.transaction_category_detail.str.endswith("_INCOME")]
    expected = nov.groupby(nov.transaction_category_detail.str.rsplit("_", n=1).str[-1]).transaction_amount.sum()
    assert {g.key: g.value for g in items} == expected.to_dict()
    assert total == int(nov.transaction_amount.sum())


def test_real_march_2025_is_empty_for_everyone_and_travel_months_known(real_store):
    march = MonthRange("2025-03", "2025-03")
    for uid in real_store.user_ids:
        assert ops.aggregate(real_store.user_frame(uid), rng=march, category="TRAVEL", by="category") == []
    travel = {u: ops.periods_with_data(real_store.user_frame(u), "TRAVEL") for u in real_store.user_ids}
    assert travel["usr_a1b2c3d4"] == ["2025-05", "2025-06", "2025-10", "2025-11", "2025-12"]
    assert travel["usr_e5f6g7h8"] == ["2025-06", "2025-11", "2025-12"]
    assert travel["usr_i9j0k1l2"] == ["2025-07"]
