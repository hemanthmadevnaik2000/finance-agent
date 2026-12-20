"""What a tool run is allowed to see: one user's rows, today's date, and an output folder."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

_SAFE_USER_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass(frozen=True)
class ToolContext:
    """Built by the pipeline for each request. The model never supplies any of this."""

    user_id: str
    df: "pd.DataFrame"  # this user's rows only
    today: date
    output_dir: Path
    data_version: str = ""

    def __post_init__(self) -> None:
        # The id becomes part of a file name, so refuse anything that could escape the folder.
        if not isinstance(self.user_id, str) or not _SAFE_USER_ID.match(self.user_id):
            raise ValueError("user_id is not safe to use in a file name")

    @property
    def data_bounds(self) -> tuple[str, str]:
        """First and last month (YYYY-MM) with any data for this user."""
        return str(self.df["month"].min()), str(self.df["month"].max())
