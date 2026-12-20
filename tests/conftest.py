"""Shared fixtures: a tiny hand-built dataset with known answers, and the real file."""

from pathlib import Path

import pandas as pd
import pytest

from finance_agent.data import TransactionData, load_transactions

REAL_FILE = Path(__file__).resolve().parents[1] / "assessment_transaction_data (1).xlsx"

COLS = [
    "user_id", "user_name", "transaction_date", "transaction_amount",
    "transaction_category_detail", "merchant_name",
]

# user A (Ann Alpha): known numbers used by the assertions in test_ops.py
_A = [
    ("2025-09-05", 1000, "RENT_HOUSING", "Landlord Co"),
    ("2025-10-05", 1000, "RENT_HOUSING", "Landlord Co"),
    ("2025-11-05", 1000, "RENT_HOUSING", "Landlord Co"),
    ("2025-11-10", 200, "GROCERIES_FOOD", "Safeway"),
    ("2025-11-12", 50, "RESTAURANT_FOOD", "Taco Place"),
    ("2025-11-20", 300, "FLIGHTS_TRAVEL", "Delta"),
    ("2025-10-01", -3000, "SALARY_INCOME", "Employer Inc"),
    ("2025-12-02", 120, "GROCERIES_FOOD", "Safeway"),
]
# user B (Ben Beta): must never leak into A's results
_B = [("2025-11-03", 777, "RENT_HOUSING", "Other Landlord")]


def make_raw() -> pd.DataFrame:
    rows = [("usr_aaaaaaaa", "Ann Alpha", *r) for r in _A] + [("usr_bbbbbbbb", "Ben Beta", *r) for r in _B]
    df = pd.DataFrame(rows, columns=["user_id", "user_name", "transaction_date", "transaction_amount",
                                     "transaction_category_detail", "merchant_name"])
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    return df


@pytest.fixture()
def raw():
    return make_raw()


@pytest.fixture()
def store(raw) -> TransactionData:
    return TransactionData(raw)


@pytest.fixture()
def a(store):
    return store.user_frame("usr_aaaaaaaa")


@pytest.fixture(scope="session")
def real_store() -> TransactionData:
    if not REAL_FILE.is_file():
        pytest.skip("assessment data file not present")
    return TransactionData(load_transactions(REAL_FILE))
