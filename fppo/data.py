from __future__ import annotations

"""Market-data validation, scorer alignment, and causal feature construction.

This module is the boundary between files on disk and the tensors consumed by
the trading environment.  Its most important job is not the indicators
themselves, but preserving a single, deterministic meaning for each axis:

* row ``t`` = one market date, in ascending chronological order;
* column/asset index ``i`` = the same asset everywhere in the project; and
* a feature stored at ``[t, i]`` only uses data available on or before ``t``.

The environment later makes a decision at ``t`` from a window ending at
``t - 1``.  Therefore, even though the feature builder can compute a feature
at ``t`` from that day's return/close, the decision timing in ``env.py`` keeps
that row out of the decision observation.  This separation is central to the
project's no-look-ahead convention.
"""

import math
from pathlib import Path
from typing import Tuple

import numpy as np
import polars as pl
from numba import njit

from .config import Config


def _column_asset_key(column: str, suffix: str) -> str:
    """Remove a field suffix while retaining the asset identifier.

    For example, ``asset_12_close`` with suffix ``_close`` becomes
    ``asset_12``.  Comparing these keys is safer than assuming separately
    sorted price/return/volume columns happen to describe the same assets.
    """
    if not column.endswith(suffix):
        raise ValueError(f"Column {column!r} does not end with {suffix!r}.")
    return column[: -len(suffix)]


def market_asset_indices(csv_path: Path) -> np.ndarray | None:
    """Read the deterministic asset index order encoded by market CSV columns.

    A scorer bundle stores its scores as a plain ``[time, asset]`` array, so
    it has no column names at use time.  Saving/checking this order prevents a
    subtle but severe bug: score for asset 3 accidentally being applied to
    asset 30.  ``scan_csv`` reads only the schema, not the whole data file.
    """
    columns = pl.scan_csv(csv_path).collect_schema().names()
    close_columns = sorted(
        column
        for column in columns
        if column.startswith("asset_") and column.endswith("_close")
    )
    if not close_columns:
        return None
    # Sorting column names makes the order deterministic.  It must match the
    # order used later by ``load_market_data`` and score-bundle creation.
    return np.asarray(
        [int(column.split("_")[1]) for column in close_columns],
        dtype=np.int32,
    )


def load_market_data(csv_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load aligned price, return, and volume matrices after strict checks.

    Returns three float32 arrays with identical shape ``[T, N]``:

    * ``prices[t, i]``: execution-price proxy for asset ``i`` on date ``t``;
    * ``rets[t, i]``: one-period return associated with date ``t``; and
    * ``volumes[t, i]``: shares traded, used by the simulator's ADV cap.

    The checks here deliberately fail rather than guess when date ordering or
    asset alignment is ambiguous.  A perfectly trained policy cannot repair
    an input file whose assets have been silently permuted.
    """
    df = pl.read_csv(csv_path)
    if "timestamp" not in df.columns:
        raise ValueError(f"{csv_path} does not contain a timestamp column.")
    # Dates must be unique and already ordered: downstream code uses integer
    # index t as "the next chronological decision", not as an arbitrary row.
    timeline = df["timestamp"].cast(pl.Utf8).to_list()
    if len(set(timeline)) != len(timeline):
        raise ValueError("Market timestamps must be unique.")
    if timeline != sorted(timeline):
        raise ValueError("Market timestamps must be sorted in ascending order.")

    # Prefer the newer ``*_price`` schema, but accept historical CSVs that
    # call execution prices ``*_close``.  We sort once and reuse this order for
    # returns and volumes, which gives every tensor the same asset axis.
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
        # If returns are omitted, derive r[t] = price[t] / price[t-1] - 1.
        # Row 0 has no predecessor, so it is conventionally kept at zero.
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
        # Missing volume is treated as one share per date.  This keeps legacy
        # files usable, but it is not economically realistic for a liquidity-
        # constrained experiment; final runs should provide real volume data.
        volumes = np.ones_like(prices, dtype=np.float32)
    # These checks protect all later divisions, impact calculations, and
    # feature statistics from propagating NaN/inf values through a rollout.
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
    """Align scorer outputs to market dates with an execution-safe lag.

    The returned array has shape ``[T, asset_count]`` and follows the market
    CSV's date and asset order exactly.  A score calculated from the close on
    date ``t`` cannot inform a close-time decision on that same date.  With the
    default ``lag=1``, the policy decision for market row ``t`` receives the
    scorer row labelled by the previous available date.  Initial rows without
    enough history receive zero scores rather than future information.

    ``score_path=None`` deliberately means "no external signal", represented
    by zeros, so the rest of the policy pipeline can keep one fixed shape.
    """
    timeline = pl.read_csv(csv_path, columns=["timestamp"])["timestamp"].cast(pl.Utf8).to_list()
    if score_path is None:
        return np.zeros((len(timeline), asset_count), dtype=np.float32)
    if lag < 0:
        raise ValueError("Selection score lag must be non-negative.")

    # Score bundles are NPZ files produced by scorer scripts.  We require both
    # date labels and the requested score key because an unlabelled matrix
    # cannot be safely joined to a new market file.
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

    # Verify array shape, finite values, dates, and (when available) stored
    # asset indices before numerical alignment.  Every check guards against a
    # different source of silent score-to-stock misassignment.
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

    # Sort by date before mapping, then shift scores backwards.  Example:
    # after alignment with lag=1, aligned[10] receives source_scores[9], not
    # source_scores[10].  This is the explicit scorer-side timing barrier.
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

    # Allocate zeros for the first ``lag`` dates: there is no eligible past
    # score yet.  Do not back-fill from the future or repeat a later signal.
    aligned = np.zeros((len(timeline), asset_count), dtype=np.float32)
    for output_index, timestamp in enumerate(timeline):
        source_index = timestamp_to_index[timestamp] - lag
        if source_index >= 0:
            aligned[output_index] = source_scores[source_index]
    return aligned


@njit
def _rolling_mean_std(series: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    """Causal rolling population mean and standard deviation for one series.

    At date ``t`` the calculation ranges from ``max(0, t-window+1)`` through
    ``t`` inclusive.  Early rows use all currently available history instead
    of being discarded.  ``@njit`` compiles the loops with Numba because this
    helper is executed once per asset for several indicators.
    """
    T = series.shape[0]
    roll_mean = np.zeros(T, dtype=np.float32)
    roll_std = np.zeros(T, dtype=np.float32)
    for t in range(T):
        # Inclusive window [start, t]; no row t+1 or later can enter it.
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
    """Legacy feature-builder interface that delegates to the rich builder.

    Older callers supplied returns only and expected a short-window feature
    tensor.  To preserve that API, this wrapper provides dummy prices and
    derives longer windows from ``window``.  New training/evaluation code
    should call ``build_feature_tensor(..., cfg=cfg)`` so all feature horizons
    are explicit in the saved configuration.
    """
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
    """Causal rolling mean used for the long price SMA feature."""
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
    """Causal compounded return: ``prod(1 + r) - 1`` over one window."""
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
    """Causal exponential moving average with standard alpha=2/(span+1)."""
    T = series.shape[0]
    out = np.zeros(T, dtype=np.float32)
    if span <= 1:
        for t in range(T):
            out[t] = series[t]
        return out
    # Recurrence only references today's observation and yesterday's EMA, so
    # it remains causal even though it summarizes a long past history.
    alpha = 2.0 / (span + 1.0)
    out[0] = series[0]
    for t in range(1, T):
        out[t] = alpha * series[t] + (1.0 - alpha) * out[t - 1]
    return out


@njit
def _rsi_from_returns(returns: np.ndarray, window: int) -> np.ndarray:
    """Return-based RSI proxy, rescaled from [0, 1] to [-1, 1].

    It uses total positive versus absolute negative returns in the historical
    window.  This is a compact oscillator feature, not an exact reproduction
    of every vendor's Wilder RSI convention.
    """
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
    """Build the project's causal, per-asset market-feature tensor.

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

    # Compute each asset independently.  Asset i does not borrow same-date
    # information from other assets here; cross-asset interactions are learned
    # later by the market encoder after this tensor is assembled.
    for i in range(N):
        r = returns[:, i].astype(np.float32)
        p = prices[:, i].astype(np.float32)

        # All indicators are first calculated for every date.  The environment
        # enforces the final t-1 observation cutoff when choosing an action.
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
            # A small denominator floor is numerical protection only; it makes
            # the z-score defined during flat/very-short early histories.
            feats[t, i, 6] = (r[t] - m_s[t]) / (s_s[t] + 1e-6)
            feats[t, i, 7] = p[t] / (sma_p_l[t] + 1e-6) - 1.0
            feats[t, i, 8] = (ema_f[t] - ema_l[t]) / (p[t] + 1e-6)
            feats[t, i, 9] = rsi[t]

    return feats


def build_feature_tensor(prices: np.ndarray, returns: np.ndarray, cfg: Config | None = None, window: int = 5) -> np.ndarray:
    """Public entry point for the feature tensor consumed by the environment.

    Inputs are aligned ``[T, N]`` price and return matrices; output is
    ``[T, N, F]``.  The normal project path passes ``cfg`` and receives the
    ten-feature representation documented above.  The ``cfg is None`` path is
    retained solely for compatibility with older callers/tests: it still uses
    the richer ten-feature builder, but derives its horizons from ``window``
    and uses dummy all-one prices for price-based indicators.

    Feature *calculation* is causal through row ``t``.  Feature *use* is made
    execution-safe by ``env.py``, which passes the policy only rows before the
    current trading date.  Both conditions are needed to make a credible
    no-look-ahead claim.
    """
    if cfg is None:
        # features: [T, N, 3] = [ret, rolling mean ret, rolling std ret]
        return build_feature_tensor_numba(returns.astype(np.float32), window)

    # Configured mode exposes multi-horizon trend, volatility, and oscillator
    # features.  ``max`` supplies defensive lower bounds for direct callers;
    # normal runs are additionally protected by ``validate_config``.  The
    # resulting horizon choices are checkpointed with the experiment.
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
