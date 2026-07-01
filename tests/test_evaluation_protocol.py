from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PACKAGE_PARENT = Path(__file__).resolve().parents[2]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from fppo.evaluation_protocol import write_split_with_history_context


def _frame(dates: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": dates,
            "asset_0_price": range(1, len(dates) + 1),
        }
    )


def test_context_prepends_history_without_duplicating_scored_rows(
    tmp_path: Path,
) -> None:
    master_path = tmp_path / "all_data.csv"
    split_path = tmp_path / "valid.csv"
    out_path = tmp_path / "valid_with_context.csv"
    master = _frame(
        [
            "2023-12-27",
            "2023-12-28",
            "2023-12-29",
            "2024-01-02",
            "2024-01-03",
        ]
    )
    split = master.iloc[3:].copy()
    master.to_csv(master_path, index=False)
    split.to_csv(split_path, index=False)

    metadata = write_split_with_history_context(
        master_path,
        split_path,
        out_path,
        history_rows=2,
    )

    context = pd.read_csv(out_path)
    assert context["timestamp"].tolist() == [
        "2023-12-28",
        "2023-12-29",
        "2024-01-02",
        "2024-01-03",
    ]
    assert context["timestamp"].iloc[metadata["history_rows"]] == "2024-01-02"
    assert metadata["evaluation_rows"] == 2


def test_context_rejects_noncontiguous_split(tmp_path: Path) -> None:
    master_path = tmp_path / "all_data.csv"
    split_path = tmp_path / "valid.csv"
    master = _frame(
        ["2023-12-29", "2024-01-02", "2024-01-03", "2024-01-04"]
    )
    split = master.iloc[[1, 3]].copy()
    master.to_csv(master_path, index=False)
    split.to_csv(split_path, index=False)

    with pytest.raises(ValueError, match="contiguous"):
        write_split_with_history_context(
            master_path,
            split_path,
            tmp_path / "context.csv",
            history_rows=1,
        )
