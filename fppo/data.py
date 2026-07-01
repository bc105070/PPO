from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import numpy as np
import polars as pl
from numba import njit

from .config import Config


def _column_asset_key(column: str, suffix: str) -> str:
    if not column.endswith(suffix):
        raise ValueError(f"Column {column!r} does not end with {suffix!r}.")
    return column[: -len(suffix)]


def market_asset_indices(csv_path: Path) -> np.ndarray | None:
    columns = pl.scan_csv(csv_path).collect_schema().names()
    close_columns = sorted(
        column
        for column in columns
        if column.startswith("asset_") and column.endswith("_close")
    )
    if not close_columns:
        return None
    return np.asarray(
        [int(column.split("_")[1]) for column in close_columns],
        dtype=np.int32,
    )


def load_market_data(csv_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = pl.read_csv(csv_path)
    if "timestamp" not in df.columns:
        raise ValueError(f"{csv_path} does not contain a timestamp column.")
    timeline = df["timestamp"].cast(pl.Utf8).to_list()
    if len(set(timeline)) != len(timeline):
        raise ValueError("Market timestamps must be unique.")
    if timeline != sorted(timeline):
        raise ValueError("Market timestamps must be sorted in ascending order.")

    price_cols = sorted([c for c in df.columns if c.endswith("_price")])
    if not price_cols:
        price_cols = sorted([c for c in df.columns if c.startswith("asset_") and c.endswith("_close")])
    if not price_cols:
        raise ValueError(f"{csv_path} does not contain asset price columns.")
    prices = df.select(price_cols).to_numpy().astype(np.float32)

    ret_cols = sorted([c for c in df.columns if c.endswith("_return")])
    if ret_cols:
        price_suffix = "_price" if price_cols[0].endswith("_price") else "_close"
        price_keys = [_column_asset_key(column, price_suffix) for column in price_cols]
        return_keys = [_column_asset_key(column, "_return") for column in ret_cols]
        if return_keys != price_keys:
            raise ValueError(
                "Price and return columns must describe the same assets in the "
                "same deterministic order."
            )
        rets = df.select(ret_cols).to_numpy().astype(np.float32)
    else:
        rets = np.zeros_like(prices, dtype=np.float32)
        rets[1:] = prices[1:] / prices[:-1] - 1.0

    vol_cols = sorted([c for c in df.columns if c.endswith("_volume")])
    if vol_cols:
        price_suffix = "_price" if price_cols[0].endswith("_price") else "_close"
        price_keys = [_column_asset_key(column, price_suffix) for column in price_cols]
        volume_keys = [_column_asset_key(column, "_volume") for column in vol_cols]
        if volume_keys != price_keys:
            raise ValueError(
                "Price and volume columns must describe the same assets in the "
                "same deterministic order."
            )
        volumes = df.select(vol_cols).to_numpy().astype(np.float32)
    else:
        volumes = np.ones_like(prices, dtype=np.float32)
    if not np.isfinite(prices).all() or np.any(prices <= 0.0):
        raise ValueError("Market prices must be finite and strictly positive.")
    if not np.isfinite(rets).all():
        raise ValueError("Market returns must be finite.")
    if not np.isfinite(volumes).all() or np.any(volumes < 0.0):
        raise ValueError("Market volumes must be finite and non-negative.")
    return prices, rets, volumes


def load_aligned_selection_scores(
    csv_path: Path,
    score_path: Path | None,
    score_key: str,
    asset_count: int,
    lag: int = 1,
) -> np.ndarray:
    """Align scorer outputs to a market timeline with an execution-safe lag."""
    timeline = pl.read_csv(csv_path, columns=["timestamp"])["timestamp"].cast(pl.Utf8).to_list()
    if score_path is None:
        return np.zeros((len(timeline), asset_count), dtype=np.float32)
    if lag < 0:
        raise ValueError("Selection score lag must be non-negative.")

    with np.load(score_path) as bundle:
        if "timestamps" not in bundle.files:
            raise ValueError(f"{score_path} does not contain timestamps.")
        if score_key not in bundle.files:
            raise ValueError(
                f"{score_path} does not contain score key {score_key!r}; "
                f"available keys are {bundle.files}."
            )
        source_timestamps = bundle["timestamps"].astype(str)
        source_scores = bundle[score_key].astype(np.float32)
        bundle_asset_indices = (
            bundle["ppo_asset_indices"].astype(np.int32)
            if "ppo_asset_indices" in bundle.files
            else None
        )

    if source_scores.ndim != 2 or source_scores.shape[1] != asset_count:
        raise ValueError(
            f"Selection scores must have shape [time, {asset_count}], "
            f"got {source_scores.shape}."
        )
    if len(source_timestamps) != len(source_scores):
        raise ValueError("Selection score timestamps and rows must have equal length.")
    if not np.isfinite(source_scores).all():
        raise ValueError("Selection score bundle contains non-finite values.")
    if len(np.unique(source_timestamps)) != len(source_timestamps):
        raise ValueError("Selection score timestamps must be unique.")
    expected_asset_indices = market_asset_indices(csv_path)
    if bundle_asset_indices is not None and expected_asset_indices is not None:
        if not np.array_equal(bundle_asset_indices, expected_asset_indices):
            raise ValueError(
                "Selection score asset order does not match the market CSV "
                "column order."
            )

    source_order = np.argsort(source_timestamps)
    source_timestamps = source_timestamps[source_order]
    source_scores = source_scores[source_order]
    timestamp_to_index = {
        timestamp: index for index, timestamp in enumerate(source_timestamps)
    }
    missing = [timestamp for timestamp in timeline if timestamp not in timestamp_to_index]
    if missing:
        raise ValueError(
            f"Selection score bundle is missing {len(missing)} market dates; "
            f"first missing date is {missing[0]}."
        )

    aligned = np.zeros((len(timeline), asset_count), dtype=np.float32)
    for output_index, timestamp in enumerate(timeline):
        source_index = timestamp_to_index[timestamp] - lag
        if source_index >= 0:
            aligned[output_index] = source_scores[source_index]
    return aligned


@njit
def _rolling_mean_std(series: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    T = series.shape[0]
    roll_mean = np.zeros(T, dtype=np.float32)
    roll_std = np.zeros(T, dtype=np.float32)
    for t in range(T):
        start = 0 if t + 1 < window else t + 1 - window
        count = t - start + 1
        s = 0.0
        for i in range(start, t + 1):
            s += series[i]
        m = s / count
        roll_mean[t] = m
        var = 0.0
        for i in range(start, t + 1):
            diff = series[i] - m
            var += diff * diff
        roll_std[t] = math.sqrt(var / count) if count > 1 else 0.0
    return roll_mean, roll_std


@njit
def build_feature_tensor_numba(returns: np.ndarray, window: int = 5) -> np.ndarray:
    # Backward-compatible wrapper: keep old signature but route to the richer feature builder
    T, N = returns.shape
    dummy_prices = np.ones((T, N), dtype=np.float32)
    return build_feature_tensor_numba_rich(
        dummy_prices,
        returns.astype(np.float32),
        window_short=window,
        window_long=max(window * 4, window + 1),
        mom_window=max(window * 4, window + 1),
        ema_fast=12,
        ema_slow=26,
        rsi_window=14,
    )


@njit
def _rolling_mean(series: np.ndarray, window: int) -> np.ndarray:
    T = series.shape[0]
    out = np.zeros(T, dtype=np.float32)
    for t in range(T):
        start = 0 if t + 1 < window else t + 1 - window
        count = t - start + 1
        s = 0.0
        for i in range(start, t + 1):
            s += series[i]
        out[t] = s / count
    return out


@njit
def _rolling_momentum(returns: np.ndarray, window: int) -> np.ndarray:
    # simple cumulative return over a rolling window: prod(1+r) - 1
    T = returns.shape[0]
    out = np.zeros(T, dtype=np.float32)
    for t in range(T):
        start = 0 if t + 1 < window else t + 1 - window
        prod = 1.0
        for i in range(start, t + 1):
            prod *= (1.0 + returns[i])
        out[t] = prod - 1.0
    return out


@njit
def _ema(series: np.ndarray, span: int) -> np.ndarray:
    T = series.shape[0]
    out = np.zeros(T, dtype=np.float32)
    if span <= 1:
        for t in range(T):
            out[t] = series[t]
        return out
    alpha = 2.0 / (span + 1.0)
    out[0] = series[0]
    for t in range(1, T):
        out[t] = alpha * series[t] + (1.0 - alpha) * out[t - 1]
    return out


@njit
def _rsi_from_returns(returns: np.ndarray, window: int) -> np.ndarray:
    # returns RSI scaled to [-1, 1] via (rsi - 0.5) * 2
    T = returns.shape[0]
    out = np.zeros(T, dtype=np.float32)
    eps = 1e-8
    for t in range(T):
        start = 0 if t + 1 < window else t + 1 - window
        gain = 0.0
        loss = 0.0
        for i in range(start, t + 1):
            r = returns[i]
            if r > 0:
                gain += r
            elif r < 0:
                loss += -r
        denom = gain + loss + eps
        rsi01 = gain / denom  # in [0,1]
        out[t] = (rsi01 - 0.5) * 2.0
    return out


@njit
def build_feature_tensor_numba_rich(
    prices: np.ndarray,
    returns: np.ndarray,
    window_short: int,
    window_long: int,
    mom_window: int,
    ema_fast: int,
    ema_slow: int,
    rsi_window: int,
) -> np.ndarray:
    """Richer per-asset feature tensor.

    Output shape: [T, N, F]
    F features (by index):
      0: return
      1: rolling mean return (short)
      2: rolling std return (short)
      3: rolling mean return (long)
      4: rolling std return (long)
      5: momentum (rolling cum return)
      6: z-score of return vs short window
      7: price / long SMA - 1
      8: EMA fast - EMA slow (normalized by price)
      9: RSI (scaled to [-1,1])
    """
    T, N = returns.shape
    F = 10
    feats = np.zeros((T, N, F), dtype=np.float32)

    for i in range(N):
        r = returns[:, i].astype(np.float32)
        p = prices[:, i].astype(np.float32)

        m_s, s_s = _rolling_mean_std(r, window_short)
        m_l, s_l = _rolling_mean_std(r, window_long)
        mom = _rolling_momentum(r, mom_window)
        sma_p_l = _rolling_mean(p, window_long)
        ema_f = _ema(p, ema_fast)
        ema_l = _ema(p, ema_slow)
        rsi = _rsi_from_returns(r, rsi_window)

        for t in range(T):
            feats[t, i, 0] = r[t]
            feats[t, i, 1] = m_s[t]
            feats[t, i, 2] = s_s[t]
            feats[t, i, 3] = m_l[t]
            feats[t, i, 4] = s_l[t]
            feats[t, i, 5] = mom[t]
            feats[t, i, 6] = (r[t] - m_s[t]) / (s_s[t] + 1e-6)
            feats[t, i, 7] = p[t] / (sma_p_l[t] + 1e-6) - 1.0
            feats[t, i, 8] = (ema_f[t] - ema_l[t]) / (p[t] + 1e-6)
            feats[t, i, 9] = rsi[t]

    return feats


def build_feature_tensor(prices: np.ndarray, returns: np.ndarray, cfg: Config | None = None, window: int = 5) -> np.ndarray:
    """Build market feature tensor.

    If cfg is provided, uses multi-scale / trend features designed to better capture market regime.
    Otherwise falls back to a simple 3-feature tensor controlled by `window`.
    """
    if cfg is None:
        # features: [T, N, 3] = [ret, rolling mean ret, rolling std ret]
        return build_feature_tensor_numba(returns.astype(np.float32), window)

    return build_feature_tensor_numba_rich(
        prices.astype(np.float32),
        returns.astype(np.float32),
        window_short=max(2, int(cfg.feat_window_short)),
        window_long=max(3, int(cfg.feat_window_long)),
        mom_window=max(3, int(cfg.feat_mom_window)),
        ema_fast=max(2, int(cfg.feat_ema_fast)),
        ema_slow=max(3, int(cfg.feat_ema_slow)),
        rsi_window=max(2, int(cfg.feat_rsi_window)),
    )
