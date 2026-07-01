from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PACKAGE_PARENT = Path(__file__).resolve().parents[2]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from fppo.build_market_dataset import build_dataset, split_by_dates


def _ohlcv(index: pd.DatetimeIndex, start_price: float) -> pd.DataFrame:
    close = np.arange(len(index), dtype=float) + start_price
    return pd.DataFrame(
        {
            "open": close - 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.full(len(index), 1_000_000.0),
        },
        index=index,
    )


def test_build_dataset_aligns_to_benchmark_without_backward_fill() -> None:
    calendar = pd.bdate_range("2023-01-02", periods=8)
    asset_a = _ohlcv(calendar, 100.0)
    asset_b = _ohlcv(calendar[2:], 200.0)
    macro = pd.DataFrame({"close": np.arange(8, dtype=float) + 4000.0}, index=calendar)

    dataset, quality = build_dataset(
        {"AAA": asset_a, "BBB": asset_b},
        {"^GSPC": macro},
        asset_tickers=["AAA", "BBB"],
        macro_tickers=["^GSPC"],
    )

    assert dataset["timestamp"].iloc[0] == calendar[2].strftime("%Y-%m-%d")
    assert len(dataset) == 6
    assert quality["rows_dropped_for_incomplete_panel"] == 2
    assert dataset.isna().sum().sum() == 0
    assert dataset["asset_0_return"].iloc[0] == 0.0
    assert dataset["asset_1_return"].iloc[0] == 0.0


def test_split_by_dates_uses_absolute_boundaries_and_purges_labels() -> None:
    dates = pd.bdate_range("2022-12-01", "2025-01-31")
    frame = pd.DataFrame({"timestamp": dates.strftime("%Y-%m-%d"), "value": np.arange(len(dates))})

    splits, metadata = split_by_dates(
        frame,
        train_end="2024-01-01",
        valid_end="2025-01-01",
        test_end="2026-01-01",
        label_horizon=5,
    )

    assert splits["train"]["timestamp"].iloc[-1] < "2024-01-01"
    assert splits["valid"]["timestamp"].iloc[0] >= "2024-01-01"
    assert splits["valid"]["timestamp"].iloc[-1] < "2025-01-01"
    assert splits["test"]["timestamp"].iloc[0] >= "2025-01-01"
    assert metadata["purged_train_rows"] == 5
    assert metadata["purged_valid_rows"] == 5
    assert set(splits["train"]["timestamp"]).isdisjoint(splits["valid"]["timestamp"])
    assert set(splits["valid"]["timestamp"]).isdisjoint(splits["test"]["timestamp"])
