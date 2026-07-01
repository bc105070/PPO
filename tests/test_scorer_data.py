from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PACKAGE_PARENT = Path(__file__).resolve().parents[2]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from fppo.prepare_scorer_data import (
    build_f0_dataset,
    build_f0_features,
    build_f1_features,
    build_f2_features,
    build_f2_selected_features,
    build_f3_features,
    build_forward_labels,
    cross_sectional_rank,
)


def _market_frame(rows: int = 40, assets: int = 3) -> pd.DataFrame:
    dates = pd.bdate_range("2020-01-01", periods=rows)
    frame = pd.DataFrame({"timestamp": dates.strftime("%Y-%m-%d")})
    for asset in range(assets):
        trend = np.arange(rows, dtype=float) * (asset + 1)
        close = 100.0 + trend + 0.1 * np.sin(np.arange(rows))
        frame[f"asset_{asset}_open"] = close - 0.2
        frame[f"asset_{asset}_high"] = close + 1.0 + 0.1 * asset
        frame[f"asset_{asset}_low"] = close - 1.0
        frame[f"asset_{asset}_close"] = close
        frame[f"asset_{asset}_volume"] = 1_000_000.0 + trend * 100.0
        frame[f"asset_{asset}_return"] = pd.Series(close).pct_change().fillna(0.0)
    return frame


def test_cross_sectional_rank_uses_average_ties_and_bounds() -> None:
    values = np.asarray([[1.0, 2.0, 2.0], [3.0, 2.0, 1.0]])
    ranks = cross_sectional_rank(values)

    assert np.all(ranks >= -1.0)
    assert np.all(ranks <= 1.0)
    assert ranks[0, 1] == ranks[0, 2]
    assert ranks[1, 0] > ranks[1, 1] > ranks[1, 2]


def test_f0_features_do_not_change_when_only_future_data_changes() -> None:
    rows, assets = 45, 3
    close = np.tile(np.linspace(100.0, 140.0, rows)[:, None], (1, assets))
    close = close * np.asarray([1.0, 1.01, 0.99])[None, :]
    high = close + 1.0
    low = close - 1.0
    volume = np.full_like(close, 1_000_000.0)

    original = build_f0_features(close, high, low, volume)
    changed_close = close.copy()
    changed_close[35:] *= 3.0
    changed = build_f0_features(changed_close, changed_close + 1.0, changed_close - 1.0, volume)

    assert np.allclose(original[:35], changed[:35], equal_nan=True)


def test_forward_label_matches_future_close_and_leaves_tail_nan() -> None:
    close = np.asarray([[100.0], [101.0], [102.0], [104.0], [108.0], [110.0], [111.0]])
    returns, ranks = build_forward_labels(close, horizon=2)

    assert np.isclose(returns[0, 0], 0.02)
    assert np.isclose(returns[3, 0], 110.0 / 104.0 - 1.0)
    assert np.isnan(returns[-2:]).all()
    assert np.isnan(ranks[-2:]).all()


def test_f0_dataset_filters_warmup_and_unavailable_labels() -> None:
    dataset = build_f0_dataset(_market_frame(), horizon=5)
    valid_indices = np.flatnonzero(dataset["valid_rows"])

    assert valid_indices[0] == 20
    assert valid_indices[-1] == 34
    assert dataset["features"].shape == (40, 3, 6)
    assert dataset["forward_return"].shape == (40, 3)
    assert dataset["forward_rank"].shape == (40, 3)


def test_f1_features_are_causal_and_append_two_features() -> None:
    rows, assets = 80, 3
    market = np.linspace(100.0, 120.0, rows)
    close = market[:, None] * np.asarray([1.0, 1.1, 0.9])[None, :]
    close += np.sin(np.arange(rows))[:, None] * np.asarray([0.2, 0.4, 0.1])[None, :]
    high = close + 1.0
    low = close - 1.0
    volume = np.full_like(close, 1_000_000.0)

    original = build_f1_features(close, high, low, volume, market)
    changed_market = market.copy()
    changed_market[70:] *= 2.0
    changed = build_f1_features(close, high, low, volume, changed_market)

    assert original.shape == (rows, assets, 8)
    assert np.allclose(original[:70], changed[:70], equal_nan=True)
    assert np.isfinite(original[60:]).all()


def test_f2_macro_interactions_are_causal_and_append_six_features() -> None:
    rows, assets = 330, 3
    time = np.arange(rows, dtype=float)
    sp500 = 4000.0 + 0.8 * time + 10.0 * np.sin(time / 20.0)
    vix = 20.0 + 2.0 * np.sin(time / 15.0)
    yields = 2.0 + 0.002 * time + 0.1 * np.cos(time / 25.0)
    close = (100.0 + 0.1 * time[:, None]) * np.asarray([1.0, 1.1, 0.9])[None, :]
    close += np.sin(time / 7.0)[:, None] * np.asarray([0.2, 0.4, 0.1])[None, :]
    high = close + 1.0
    low = close - 1.0
    volume = np.full_like(close, 1_000_000.0)

    original = build_f2_features(close, high, low, volume, sp500, vix, yields)
    changed_vix = vix.copy()
    changed_vix[310:] *= 2.0
    changed = build_f2_features(close, high, low, volume, sp500, changed_vix, yields)

    assert original.shape == (rows, assets, 14)
    assert np.allclose(original[:310], changed[:310], equal_nan=True)
    assert np.isfinite(original[271:]).all()

    selected = build_f2_selected_features(close, high, low, volume, sp500, vix, yields)
    assert selected.shape == (rows, assets, 10)
    assert np.allclose(selected, original[:, :, :10], equal_nan=True)


def test_f3_cross_asset_features_are_causal_and_append_five_features() -> None:
    rows, assets = 340, 5
    time = np.arange(rows, dtype=float)
    sp500 = 4000.0 + 0.7 * time + 8.0 * np.sin(time / 17.0)
    vix = 19.0 + 2.0 * np.sin(time / 13.0)
    yields = 2.0 + 0.001 * time + 0.08 * np.cos(time / 21.0)
    close = np.empty((rows, assets), dtype=float)
    for asset in range(assets):
        close[:, asset] = (
            80.0
            + (0.04 + 0.015 * asset) * time
            + (0.5 + 0.1 * asset) * np.sin(time / (5.0 + asset))
        )
    high = close * 1.01
    low = close * 0.99
    volume = 1_000_000.0 + time[:, None] * (100.0 + 10.0 * np.arange(assets))

    original = build_f3_features(close, high, low, volume, sp500, vix, yields)
    changed_close = close.copy()
    changed_close[320:] *= np.linspace(1.5, 2.0, assets)
    changed = build_f3_features(
        changed_close,
        changed_close * 1.01,
        changed_close * 0.99,
        volume,
        sp500,
        vix,
        yields,
    )

    assert original.shape == (rows, assets, 15)
    assert np.allclose(original[:320], changed[:320], equal_nan=True)
    assert np.isfinite(original[271:]).all()
