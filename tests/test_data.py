import pandas as pd
import pytest

from finance_agent.data import (
    TransactionData, build_profile, collect_pii, data_version, load_transactions, prepare_frame,
)
from finance_agent.errors import DataError, UserNotFound


def test_prepare_derives_columns(raw):
    df, report = prepare_frame(raw)
    assert report == {"input_rows": 9, "dropped_rows": 0}
    row = df[df.transaction_category_detail == "FLIGHTS_TRAVEL"].iloc[0]
    assert (row.parent_category, row.sub_category, row.month) == ("TRAVEL", "FLIGHTS", "2025-11")
    assert str(df["transaction_amount"].dtype) == "int64"


def test_parent_is_text_after_last_underscore(raw):
    raw.loc[0, "transaction_category_detail"] = "fast_food_dining"  # lower case, extra underscore
    df, _ = prepare_frame(raw)
    r = df[df.transaction_category_detail == "FAST_FOOD_DINING"].iloc[0]
    assert (r.sub_category, r.parent_category) == ("FAST_FOOD", "DINING")


def test_blank_and_malformed_rows_are_dropped_and_counted(raw):
    bad = pd.DataFrame([
        [None, None, None, None, None, None],                       # blank row
        ["usr_aaaaaaaa", "Ann Alpha", "2025-11-01", 10, "NOUNDERSCORE", "X"],  # no parent
        ["usr_aaaaaaaa", "Ann Alpha", "not a date", 10, "COFFEE_FOOD", "X"],
        ["usr_aaaaaaaa", "Ann Alpha", "2025-11-01", "abc", "COFFEE_FOOD", "X"],
        ["usr_aaaaaaaa", "Ann Alpha", "2025-11-01", 10, "COFFEE_FOOD", "   "],  # blank merchant
    ], columns=raw.columns)
    df, report = prepare_frame(pd.concat([raw, bad], ignore_index=True))
    assert report["dropped_rows"] == 5 and len(df) == 9


def test_missing_columns_and_empty_input():
    with pytest.raises(DataError):
        prepare_frame(pd.DataFrame({"user_id": ["x"]}))
    with pytest.raises(DataError):
        prepare_frame(pd.DataFrame(columns=["user_id", "user_name", "transaction_date",
                                            "transaction_amount", "transaction_category_detail",
                                            "merchant_name"]))


def test_load_errors_do_not_leak_paths(tmp_path):
    with pytest.raises(DataError) as e:
        load_transactions(tmp_path / "secret_name.xlsx")
    assert "secret_name" not in e.value.detail


def test_user_frames_are_isolated_copies(store):
    a, b = store.user_frame("usr_aaaaaaaa"), store.user_frame("usr_bbbbbbbb")
    assert set(a.user_id) == {"usr_aaaaaaaa"} and set(b.user_id) == {"usr_bbbbbbbb"}
    a.loc[:, "transaction_amount"] = 0  # mutating the copy must not touch the store
    assert store.user_frame("usr_aaaaaaaa").transaction_amount.sum() != 0


@pytest.mark.parametrize("bad", ["usr_zzzzzzzz", "", None, "../etc"])
def test_unknown_user(store, bad):
    assert not store.has_user(bad) if isinstance(bad, str) else True
    with pytest.raises(UserNotFound):
        store.user_frame(bad)


def test_profile(store):
    p = build_profile(store.user_frame("usr_aaaaaaaa"))
    assert p.name == "Ann Alpha"
    assert (p.date_min, p.date_max) == ("2025-09-05", "2025-12-02")
    assert p.top_categories[0] == ("HOUSING", 3000.0)
    assert "INCOME" not in p.categories and "INCOME" not in dict(p.top_categories)
    # spend 3000+250+300+120 = 3670 over Sep..Dec (4 calendar months)
    assert p.avg_monthly_spend == 917.5
    assert p.watermark == (8, "2025-12-02")
    assert p.months_with_data == ("2025-09", "2025-10", "2025-11", "2025-12")


def test_watermark_changes_when_data_grows(raw):
    before = build_profile(TransactionData(raw).user_frame("usr_aaaaaaaa")).watermark
    extra = raw.iloc[[0]].copy()
    extra["transaction_date"] = pd.Timestamp("2025-12-20")
    after = build_profile(TransactionData(pd.concat([raw, extra])).user_frame("usr_aaaaaaaa")).watermark
    assert before != after


def test_data_version_tracks_content(raw):
    v1 = data_version(prepare_frame(raw)[0])
    changed = raw.copy()
    changed.loc[0, "transaction_amount"] += 1
    assert v1 == data_version(prepare_frame(raw)[0]) != data_version(prepare_frame(changed)[0])


def test_pii_values(store):
    assert {"Ann Alpha", "Ben Beta"} == set(store.pii.names)
    assert "Safeway" in store.pii.merchants
    assert collect_pii(store.user_frame("usr_bbbbbbbb")).merchants == {"Other Landlord"}


# --- real file ---------------------------------------------------------------
def test_real_data_shape(real_store):
    assert real_store.report == {"input_rows": 347, "dropped_rows": 0}
    assert set(real_store.user_ids) == {"usr_a1b2c3d4", "usr_e5f6g7h8", "usr_i9j0k1l2"}
    sizes = {u: len(real_store.user_frame(u)) for u in real_store.user_ids}
    assert sizes == {"usr_a1b2c3d4": 117, "usr_e5f6g7h8": 124, "usr_i9j0k1l2": 106}


def test_real_profiles_are_sane(real_store):
    for uid in real_store.user_ids:
        p = build_profile(real_store.user_frame(uid))
        assert p.avg_monthly_spend > 0 and p.top_categories and "INCOME" not in p.categories
        assert p.date_min >= "2025-05-01" and p.date_max <= "2025-12-31"
