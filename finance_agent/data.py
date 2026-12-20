"""Load, validate and clean the transactions table; slice one user; build profiles.

Conventions (from the spec and checked against the data):
  * transaction_amount is signed whole dollars. Positive = money out (spending),
    negative = money in (salary, refunds, cashback).
  * transaction_category_detail is SUBCATEGORY_PARENT; the parent is the text after
    the LAST underscore.
  * INCOME is a parent category and is never counted as spend.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from .contracts import PiiValues, UserProfile
from .errors import DataError, UserNotFound

INCOME = "INCOME"
REQUIRED_COLUMNS = [
    "user_id",
    "user_name",
    "transaction_date",
    "transaction_amount",
    "transaction_category_detail",
    "merchant_name",
]
_STR_COLUMNS = ["user_id", "user_name", "transaction_category_detail", "merchant_name"]
_CATEGORY_RE = r"^(?P<sub_category>.+)_(?P<parent_category>[^_]+)$"


def prepare_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Validate and clean a raw transactions frame.

    Drops blank or malformed rows (counted in the report), parses dates, makes amounts
    integers, and adds `parent_category`, `sub_category` and `month` (YYYY-MM).
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"missing columns: {missing}")

    out = df[REQUIRED_COLUMNS].copy()
    n_in = len(out)

    for col in _STR_COLUMNS:
        s = out[col].astype("string").str.strip()
        out[col] = s.mask(s == "")
    out["transaction_category_detail"] = out["transaction_category_detail"].str.upper()
    out["transaction_date"] = pd.to_datetime(out["transaction_date"], errors="coerce")
    out["transaction_amount"] = pd.to_numeric(out["transaction_amount"], errors="coerce")

    parts = out["transaction_category_detail"].str.extract(_CATEGORY_RE)
    out = pd.concat([out, parts], axis=1)

    out = out.dropna(subset=REQUIRED_COLUMNS + ["sub_category", "parent_category"])
    if out.empty:
        raise DataError("no valid rows after cleaning")

    out["transaction_date"] = out["transaction_date"].dt.normalize()
    out["transaction_amount"] = out["transaction_amount"].round().astype("int64")
    out["month"] = out["transaction_date"].dt.strftime("%Y-%m")
    out = out.sort_values(["user_id", "transaction_date"], kind="stable").reset_index(drop=True)

    return out, {"input_rows": n_in, "dropped_rows": n_in - len(out)}


def load_transactions(path: str | Path, sheet: str = "Transactions") -> pd.DataFrame:
    """Read the Excel sheet into a raw frame (cleaning happens in prepare_frame)."""
    p = Path(path)
    if not p.is_file():
        raise DataError("data file not found")
    try:
        return pd.read_excel(p, sheet_name=sheet)
    except Exception as e:  # unreadable workbook, missing sheet, ...
        raise DataError(f"could not read workbook ({type(e).__name__})") from e


def data_version(df: pd.DataFrame) -> str:
    """Short content hash; changes whenever the data changes (used for cache invalidation)."""
    h = pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()
    return hashlib.sha256(h).hexdigest()[:12]


def collect_pii(df: pd.DataFrame) -> PiiValues:
    return PiiValues(
        names=frozenset(df["user_name"].dropna().astype(str)),
        merchants=frozenset(df["merchant_name"].dropna().astype(str)),
    )


def watermark(user_df: pd.DataFrame) -> tuple[int, str]:
    """(row count, latest transaction date): cheap staleness check for a cached profile."""
    return len(user_df), user_df["transaction_date"].max().date().isoformat()


def build_profile(user_df: pd.DataFrame) -> UserProfile:
    """Spec profile: name, date range, top categories, average monthly spend."""
    if user_df.empty:
        raise ValueError("cannot profile an empty frame")
    spend = user_df[user_df["parent_category"] != INCOME]
    by_cat = spend.groupby("parent_category")["transaction_amount"].sum()
    top = sorted(((str(k), float(v)) for k, v in by_cat.items()), key=lambda kv: (-kv[1], kv[0]))

    first, last = user_df["month"].min(), user_df["month"].max()
    (y0, m0), (y1, m1) = (int(first[:4]), int(first[5:])), (int(last[:4]), int(last[5:]))
    span = (y1 - y0) * 12 + (m1 - m0) + 1  # calendar months covered, gaps included

    return UserProfile(
        user_id=str(user_df["user_id"].iloc[0]),
        name=str(user_df["user_name"].iloc[0]),
        date_min=user_df["transaction_date"].min().date().isoformat(),
        date_max=user_df["transaction_date"].max().date().isoformat(),
        top_categories=tuple(top[:5]),
        avg_monthly_spend=round(float(spend["transaction_amount"].sum()) / span, 2),
        months_with_data=tuple(sorted(str(m) for m in user_df["month"].unique())),
        categories=tuple(sorted(str(c) for c in by_cat.index)),
        watermark=watermark(user_df),
    )


class TransactionData:
    """The cleaned table, split per user. The only place that holds every user's rows.

    Everything downstream receives a single user's frame from `user_frame`.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        cleaned, self.report = prepare_frame(df)
        self._users = {
            str(uid): g.reset_index(drop=True) for uid, g in cleaned.groupby("user_id", sort=True)
        }
        self.version = data_version(cleaned)
        self.pii = collect_pii(cleaned)

    @property
    def user_ids(self) -> tuple[str, ...]:
        return tuple(self._users)

    def has_user(self, user_id: str) -> bool:
        return user_id in self._users

    def user_frame(self, user_id: str) -> pd.DataFrame:
        """A copy of this user's rows. Raises UserNotFound for an unknown id."""
        try:
            return self._users[user_id].copy()
        except (KeyError, TypeError):
            raise UserNotFound("unknown user_id") from None
