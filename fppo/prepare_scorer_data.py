from __future__ import annotations

"""Create leakage-safe datasets for the supervised cross-sectional scorer.

This script prepares a *prediction* task that can optionally supply a signal
to PPO; it does not train PPO and it does not decide final portfolio weights.
For every date ``t`` and asset ``i``, it creates:

* ``X[t, i, :]``: information from asset OHLCV (and optional macro data) known
  at or before ``t``; and
* ``y[t, i]``: the outcome over the following ``horizon`` trading days.

The central timing contract is therefore ``features at t -> label from t to
t+horizon``.  Because a future label may cross a train/validation/test border,
this file explicitly validates a temporal embargo before writing each split.
That check is what makes a fitted scorer's reported validation/test result a
time-respecting experiment rather than a random-table prediction exercise.
"""

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


# F0 is the smallest, asset-only baseline.  Names are persisted alongside the
# NumPy arrays, so a scorer/checkpoint can be interpreted without relying on
# a hard-coded feature-column convention.
FEATURE_NAMES = [
    "reversal_1d_rank",
    "momentum_5d_rank",
    "momentum_20d_rank",
    "volatility_20d_rank",
    "range_20d_rank",
    "volume_shock_20d_rank",
]

# -----------------------------------------------------------------------------
# Feature-set contracts: F0 is price/volume only; F1–F3 add market context.
# -----------------------------------------------------------------------------

F1_FEATURE_NAMES = FEATURE_NAMES + [
    "beta_adjusted_momentum_5d_rank",
    "market_beta_60d_rank",
]

F2_FEATURE_NAMES = F1_FEATURE_NAMES + [
    "sp500_momentum_state_x_beta_adjusted_momentum",
    "sp500_momentum_state_x_market_beta",
    "vix_level_state_x_beta_adjusted_momentum",
    "vix_level_state_x_market_beta",
    "yield_change_state_x_beta_adjusted_momentum",
    "yield_change_state_x_market_beta",
]

F2_SELECTED_FEATURE_NAMES = F2_FEATURE_NAMES[:10]

F3_FEATURE_NAMES = F2_SELECTED_FEATURE_NAMES + [
    "market_residual_momentum_20d_rank",
    "average_correlation_60d_rank",
    "pca_first_loading_60d_rank",
    "downside_volatility_20d_rank",
    "volume_stability_20d_rank",
]


def _asset_indices(columns: Sequence[str]) -> list[int]:
    """Return the fixed asset axis after validating ``asset_0`` ... numbering.

    The scorer stores plain arrays rather than labelled DataFrames.  Requiring
    contiguous zero-based indices makes array column ``i`` unambiguously mean
    ``asset_i`` in features, labels, ticker mapping, and later PPO alignment.
    """
    indices = {
        int(column.split("_")[1])
        for column in columns
        if column.startswith("asset_") and column.endswith("_close")
    }
    if not indices:
        raise ValueError("No asset close columns were found.")
    ordered = sorted(indices)
    if ordered != list(range(len(ordered))):
        raise ValueError(f"Asset indices must be contiguous from zero, got {ordered}.")
    return ordered


def _matrix(frame: pd.DataFrame, indices: Sequence[int], field: str) -> np.ndarray:
    """Extract one aligned OHLCV field as a float64 ``[time, asset]`` matrix.

    ``float64`` is used while rolling statistics are built to reduce numerical
    accumulation error; the final model-ready feature/label arrays are cast to
    float32 before they are stored.
    """
    columns = [f"asset_{index}_{field}" for index in indices]
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns for {field}: {missing}")
    return frame.loc[:, columns].to_numpy(dtype=np.float64)


def cross_sectional_rank(values: np.ndarray) -> np.ndarray:
    """Rank assets *within each date* and scale ranks to ``[-1, 1]``.

    If five assets have same-day values ``[2, 4, 1, 3, 5]``, their ranks are
    ``[2, 4, 1, 3, 5]`` and the scaled values become ``[-0.5, 0.5, -1, 0, 1]``.
    This removes common market-wide level shifts and makes the scorer learn
    "which stock looks strongest today" rather than absolute units.  Ties use
    their average rank.  Ranking occurs only across assets on the same date;
    it never accesses another date, future or otherwise.
    """
    if values.ndim != 2:
        raise ValueError(f"Expected [time, asset] values, got shape {values.shape}.")
    # Ranking is performed independently per date, so no future cross-section is used.
    ranked = pd.DataFrame(values).rank(axis=1, method="average").to_numpy(dtype=np.float64)
    # With N finite assets: rank 1 maps to -1 and rank N maps to +1.  If only
    # one asset is finite, ranking conveys no cross-sectional information, so
    # return zero instead of creating a meaningless extreme value.
    counts = np.isfinite(values).sum(axis=1, keepdims=True).astype(np.float64)
    denominator = np.maximum(counts - 1.0, 1.0)
    normalized = 2.0 * (ranked - 1.0) / denominator - 1.0
    normalized = np.where(counts <= 1.0, 0.0, normalized)
    normalized[~np.isfinite(values)] = np.nan
    return normalized.astype(np.float32)


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Trailing per-asset mean; first ``window-1`` rows stay NaN.

    ``min_periods=window`` deliberately differs from the PPO feature builder:
    the scorer removes warm-up rows instead of estimating a 20-day statistic
    from only two early observations.  This makes all retained examples have
    the intended information history.
    """
    return (
        pd.DataFrame(values)
        .rolling(window=window, min_periods=window)
        .mean()
        .to_numpy(dtype=np.float64)
    )


def _rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    """Trailing population standard deviation, retaining NaN during warm-up."""
    return (
        pd.DataFrame(values)
        .rolling(window=window, min_periods=window)
        .std(ddof=0)
        .to_numpy(dtype=np.float64)
    )


def _rolling_zscore_1d(values: np.ndarray, window: int = 252) -> np.ndarray:
    """Causally standardize one macro series against its trailing history.

    For example, a high VIX level is judged relative to the previous 252
    trading days, rather than against the full 2015--2025 sample.  The latter
    would leak future regime information into early dates.
    """
    series = pd.Series(values, dtype=np.float64)
    mean = series.rolling(window, min_periods=window).mean()
    std = series.rolling(window, min_periods=window).std(ddof=0)
    return ((series - mean) / std.where(std > 1e-12)).to_numpy(dtype=np.float64)


def _rolling_beta(
    asset_returns: np.ndarray,
    market_returns: np.ndarray,
    window: int = 60,
) -> np.ndarray:
    """Estimate each asset's trailing beta to aligned market returns.

    For every date and asset this implements ``cov(asset, market)/var(market)``
    over the preceding ``window`` returns.  A beta near 1 means the asset has
    recently moved much like the market; a beta near 0 means weak market
    sensitivity.  Near-zero market variance produces NaN instead of an
    unstable division, and such warm-up/problem rows are filtered later.
    """
    if asset_returns.ndim != 2 or market_returns.ndim != 1:
        raise ValueError("Expected asset returns [time, asset] and market returns [time].")
    if asset_returns.shape[0] != market_returns.shape[0]:
        raise ValueError("Asset and market return timelines must match.")

    asset_frame = pd.DataFrame(asset_returns)
    market_series = pd.Series(market_returns)
    # E[xy] - E[x]E[y] is covariance.  All rolling operations end at the
    # current row, hence beta_t is available once that day's return is known.
    asset_mean = asset_frame.rolling(window, min_periods=window).mean()
    market_mean = market_series.rolling(window, min_periods=window).mean()
    cross_mean = asset_frame.mul(market_series, axis=0).rolling(window, min_periods=window).mean()
    covariance = cross_mean - asset_mean.mul(market_mean, axis=0)
    market_variance = (
        market_series.pow(2).rolling(window, min_periods=window).mean()
        - market_mean.pow(2)
    )
    return covariance.div(market_variance.where(market_variance.abs() > 1e-12), axis=0).to_numpy(
        dtype=np.float64
    )


def build_f0_features(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    volume: np.ndarray,
) -> np.ndarray:
    """Build F0: six asset-only causal features, shape ``[T, N, 6]``.

    F0 is the controlled baseline: it needs only the selected assets' OHLCV
    data, with no benchmark, VIX, yield, or cross-asset structure inputs.  All
    six raw indicators are cross-sectionally ranked per date before return.
    """
    if not (close.shape == high.shape == low.shape == volume.shape):
        raise ValueError("OHLCV matrices must have identical shapes.")
    if close.ndim != 2:
        raise ValueError(f"Expected [time, asset] OHLCV matrices, got {close.shape}.")

    # Each shift compares today with an earlier price.  The leading rows are
    # invalid by design because the requested history does not yet exist.
    returns_1d = np.full_like(close, np.nan, dtype=np.float64)
    returns_1d[1:] = close[1:] / close[:-1] - 1.0

    momentum_5d = np.full_like(close, np.nan, dtype=np.float64)
    momentum_5d[5:] = close[5:] / close[:-5] - 1.0

    momentum_20d = np.full_like(close, np.nan, dtype=np.float64)
    momentum_20d[20:] = close[20:] / close[:-20] - 1.0

    volatility_20d = _rolling_std(returns_1d, 20)
    # Range is normalized by price, making a $2 intraday range comparable
    # across a $20 and a $200 stock.
    intraday_range = (high - low) / np.maximum(close, 1e-12)
    range_20d = _rolling_mean(intraday_range, 20)

    log_volume = np.log1p(np.maximum(volume, 0.0))
    volume_shock = log_volume - _rolling_mean(log_volume, 20)

    # Feature 0 negates one-day return: a stock that fell most yesterday ranks
    # highest, expressing a short-horizon reversal hypothesis.  The other
    # features encode medium-term trend, risk/range, and unusual volume.
    raw_features = [
        -returns_1d,
        momentum_5d,
        momentum_20d,
        volatility_20d,
        range_20d,
        volume_shock,
    ]
    ranked_features = [cross_sectional_rank(feature) for feature in raw_features]
    return np.stack(ranked_features, axis=-1).astype(np.float32)


def build_f1_features(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    volume: np.ndarray,
    market_close: np.ndarray,
    beta_window: int = 60,
) -> np.ndarray:
    """Build F1 by appending market-relative strength and rolling beta to F0.

    ``beta_adjusted_momentum = asset_5d_momentum - beta * market_5d_momentum``
    asks whether an asset outperformed what its recent market exposure would
    predict.  The second addition exposes beta itself, so the scorer can learn
    different rankings in high- and low-market-sensitivity stocks.
    """
    if market_close.ndim != 1 or market_close.shape[0] != close.shape[0]:
        raise ValueError("market_close must be a one-dimensional series aligned with assets.")

    f0 = build_f0_features(close, high, low, volume)
    asset_returns = np.full_like(close, np.nan, dtype=np.float64)
    asset_returns[1:] = close[1:] / close[:-1] - 1.0
    market_returns = np.full(market_close.shape[0], np.nan, dtype=np.float64)
    market_returns[1:] = market_close[1:] / market_close[:-1] - 1.0
    beta = _rolling_beta(asset_returns, market_returns, window=beta_window)

    asset_momentum_5d = np.full_like(close, np.nan, dtype=np.float64)
    asset_momentum_5d[5:] = close[5:] / close[:-5] - 1.0
    market_momentum_5d = np.full(market_close.shape[0], np.nan, dtype=np.float64)
    market_momentum_5d[5:] = market_close[5:] / market_close[:-5] - 1.0
    # ``[:, None]`` broadcasts the one market return across all asset columns.
    beta_adjusted_momentum = asset_momentum_5d - beta * market_momentum_5d[:, None]

    additions = np.stack(
        [
            cross_sectional_rank(beta_adjusted_momentum),
            cross_sectional_rank(beta),
        ],
        axis=-1,
    )
    return np.concatenate([f0, additions], axis=-1).astype(np.float32)


def build_f2_features(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    volume: np.ndarray,
    sp500_close: np.ndarray,
    vix_close: np.ndarray,
    yield_close: np.ndarray,
    norm_window: int = 252,
) -> np.ndarray:
    """Build F2 by appending six macro-regime interactions to F1.

    F2 first converts three market-state variables into causal 252-day
    z-scores: S&P 500 20-day momentum, log VIX level, and 20-day yield change.
    Each state is then multiplied by two asset-specific F1 signals.  This does
    not simply tell the scorer "VIX is high" (that value is identical for all
    assets on one date and would vanish under ranking); it asks, for example,
    whether beta-adjusted momentum has a different implication when VIX is
    unusually high.
    """
    f1 = build_f1_features(close, high, low, volume, sp500_close)
    timeline = close.shape[0]
    for name, series in {
        "sp500_close": sp500_close,
        "vix_close": vix_close,
        "yield_close": yield_close,
    }.items():
        if series.ndim != 1 or len(series) != timeline:
            raise ValueError(f"{name} must be one-dimensional and aligned with assets.")

    sp500_momentum_20d = np.full(timeline, np.nan, dtype=np.float64)
    sp500_momentum_20d[20:] = sp500_close[20:] / sp500_close[:-20] - 1.0
    vix_log_level = np.log(np.maximum(vix_close, 1e-12))
    yield_change_20d = np.full(timeline, np.nan, dtype=np.float64)
    yield_change_20d[20:] = yield_close[20:] - yield_close[:-20]

    macro_states = [
        _rolling_zscore_1d(sp500_momentum_20d, window=norm_window),
        _rolling_zscore_1d(vix_log_level, window=norm_window),
        _rolling_zscore_1d(yield_change_20d, window=norm_window),
    ]
    # Cap exceptional macro observations and scale all states to [-1, 1], so a
    # single crisis observation cannot dominate the linear scorer's input.
    macro_states = [np.clip(state, -3.0, 3.0) / 3.0 for state in macro_states]

    beta_adjusted_momentum = f1[:, :, 6].astype(np.float64)
    market_beta = f1[:, :, 7].astype(np.float64)
    interactions: list[np.ndarray] = []
    for state in macro_states:
        interactions.append(state[:, None] * beta_adjusted_momentum)
        interactions.append(state[:, None] * market_beta)

    interaction_tensor = np.stack(interactions, axis=-1).astype(np.float32)
    return np.concatenate([f1, interaction_tensor], axis=-1).astype(np.float32)


def build_f2_selected_features(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    volume: np.ndarray,
    sp500_close: np.ndarray,
    vix_close: np.ndarray,
    yield_close: np.ndarray,
) -> np.ndarray:
    """Return the pre-registered first ten F2 features used by the F3 base.

    This is feature selection by a fixed column contract, not selection made
    after observing a test result.  It keeps F3 compact while retaining F0,
    F1, and the first two macro interactions.
    """
    return build_f2_features(
        close,
        high,
        low,
        volume,
        sp500_close,
        vix_close,
        yield_close,
    )[:, :, : len(F2_SELECTED_FEATURE_NAMES)]


def _rolling_cross_asset_structure(
    asset_returns: np.ndarray,
    window: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute causal cross-asset correlation and first-PCA loading.

    At each eligible date this forms a correlation matrix from only the last
    ``window`` return rows.  For every asset it returns (1) average correlation
    with the other assets and (2) its loading on the broad first principal
    component.  These quantify crowding/common-factor exposure rather than a
    stock's stand-alone trend.
    """
    timeline, asset_count = asset_returns.shape
    average_correlation = np.full_like(asset_returns, np.nan, dtype=np.float64)
    first_loading = np.full_like(asset_returns, np.nan, dtype=np.float64)
    for end in range(window - 1, timeline):
        # Inclusive historical slice; no row after ``end`` is included.
        sample = asset_returns[end - window + 1 : end + 1]
        if not np.isfinite(sample).all():
            continue
        standardized = sample - sample.mean(axis=0, keepdims=True)
        scale = standardized.std(axis=0, ddof=0, keepdims=True)
        standardized = standardized / np.maximum(scale, 1e-12)
        correlation = standardized.T @ standardized / float(window)
        average_correlation[end] = (
            correlation.sum(axis=1) - np.diag(correlation)
        ) / max(asset_count - 1, 1)
        eigenvalues, eigenvectors = np.linalg.eigh(correlation)
        loading = eigenvectors[:, int(np.argmax(eigenvalues))]
        # An eigenvector and its negative represent the same PCA component.
        # Choose a consistent sign so the feature does not flip arbitrarily.
        if loading.sum() < 0.0:
            loading = -loading
        first_loading[end] = loading
    return average_correlation, first_loading


def build_f3_features(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    volume: np.ndarray,
    sp500_close: np.ndarray,
    vix_close: np.ndarray,
    yield_close: np.ndarray,
    structure_window: int = 60,
) -> np.ndarray:
    """Build F3: F2-selected plus five causal residual/risk-structure features.

    F3 adds residual 20-day momentum, average correlation, first PCA loading,
    downside volatility, and volume stability.  It is the richest scorer
    feature stage, hence also the most likely to overfit; its comparison must
    retain the same temporal split protocol as F0--F2.
    """
    f2_selected = build_f2_selected_features(
        close,
        high,
        low,
        volume,
        sp500_close,
        vix_close,
        yield_close,
    )
    asset_returns = np.full_like(close, np.nan, dtype=np.float64)
    asset_returns[1:] = close[1:] / close[:-1] - 1.0
    market_returns = np.full(len(sp500_close), np.nan, dtype=np.float64)
    market_returns[1:] = sp500_close[1:] / sp500_close[:-1] - 1.0
    beta = _rolling_beta(asset_returns, market_returns, window=structure_window)

    asset_momentum_20d = np.full_like(close, np.nan, dtype=np.float64)
    asset_momentum_20d[20:] = close[20:] / close[:-20] - 1.0
    market_momentum_20d = np.full(len(sp500_close), np.nan, dtype=np.float64)
    market_momentum_20d[20:] = sp500_close[20:] / sp500_close[:-20] - 1.0
    residual_momentum = asset_momentum_20d - beta * market_momentum_20d[:, None]

    average_correlation, first_loading = _rolling_cross_asset_structure(
        asset_returns,
        window=structure_window,
    )
    # Squaring only negative returns measures harmful movement, unlike ordinary
    # volatility which treats equally large gains and losses symmetrically.
    downside_returns = np.minimum(asset_returns, 0.0)
    downside_volatility = np.sqrt(_rolling_mean(downside_returns**2, 20))
    log_volume = np.log1p(np.maximum(volume, 0.0))
    volume_instability = _rolling_std(log_volume, 20)
    volume_stability = -volume_instability

    additions = np.stack(
        [
            cross_sectional_rank(residual_momentum),
            cross_sectional_rank(average_correlation),
            cross_sectional_rank(first_loading),
            cross_sectional_rank(downside_volatility),
            cross_sectional_rank(volume_stability),
        ],
        axis=-1,
    ).astype(np.float32)
    return np.concatenate([f2_selected, additions], axis=-1).astype(np.float32)


def build_forward_labels(close: np.ndarray, horizon: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Create prediction targets, never feature inputs, from future returns.

    ``forward_return[t, i] = close[t+horizon, i] / close[t, i] - 1``.  The
    rank version says which assets will outperform peers over that same future
    period.  It is legitimate for these arrays to use the future because they
    are training labels; the feature arrays must never use them.  Final rows
    have no observable future outcome and remain NaN.
    """
    if horizon <= 0:
        raise ValueError("horizon must be positive.")
    if close.ndim != 2:
        raise ValueError(f"Expected [time, asset] close matrix, got {close.shape}.")

    forward_return = np.full_like(close, np.nan, dtype=np.float64)
    # Leave the final horizon rows invalid: their outcome is not observed yet.
    forward_return[:-horizon] = close[horizon:] / close[:-horizon] - 1.0
    forward_rank = cross_sectional_rank(forward_return)
    return forward_return.astype(np.float32), forward_rank


def build_scorer_dataset(
    frame: pd.DataFrame,
    stage: str = "f0",
    horizon: int = 5,
) -> dict[str, np.ndarray]:
    """Build one full timeline of scorer features and labels before splitting.

    Splitting happens later so every stage shares identical date alignment and
    validity rules.  The returned ``valid_rows`` mask removes both feature
    warm-up dates (for example first 60/252 observations) and terminal dates
    whose forward labels cannot yet be known.
    """
    if "timestamp" not in frame.columns:
        raise ValueError("Expected a timestamp column.")

    data = frame.copy()
    timestamps = pd.to_datetime(data["timestamp"], errors="raise")
    if not timestamps.is_monotonic_increasing:
        raise ValueError("Input timestamps must be sorted in ascending order.")
    if timestamps.duplicated().any():
        raise ValueError("Input timestamps contain duplicates.")

    indices = _asset_indices(data.columns)
    close = _matrix(data, indices, "close")
    high = _matrix(data, indices, "high")
    low = _matrix(data, indices, "low")
    volume = _matrix(data, indices, "volume")

    # Each stage nests the preceding one: F0 (asset OHLCV), F1 (+ benchmark),
    # F2 (+ macro interactions), F2_selected (fixed compact subset), F3
    # (+ cross-asset structure).  Required input columns grow accordingly.
    stage_normalized = stage.lower()
    if stage_normalized == "f0":
        features = build_f0_features(close, high, low, volume)
        feature_names = FEATURE_NAMES
    elif stage_normalized == "f1":
        market_column = "macro_^GSPC_close"
        if market_column not in data.columns:
            raise ValueError(f"F1 requires {market_column}.")
        market_close = data[market_column].to_numpy(dtype=np.float64)
        features = build_f1_features(close, high, low, volume, market_close)
        feature_names = F1_FEATURE_NAMES
    elif stage_normalized in {"f2", "f2_selected", "f3"}:
        required_macro_columns = [
            "macro_^GSPC_close",
            "macro_^VIX_close",
            "macro_^TNX_close",
        ]
        missing_macro = [
            column for column in required_macro_columns if column not in data.columns
        ]
        if missing_macro:
            raise ValueError(f"F2 requires macro columns: {missing_macro}")
        builders = {
            "f2": build_f2_features,
            "f2_selected": build_f2_selected_features,
            "f3": build_f3_features,
        }
        builder = builders[stage_normalized]
        features = builder(
            close,
            high,
            low,
            volume,
            data["macro_^GSPC_close"].to_numpy(dtype=np.float64),
            data["macro_^VIX_close"].to_numpy(dtype=np.float64),
            data["macro_^TNX_close"].to_numpy(dtype=np.float64),
        )
        feature_names = {
            "f2": F2_FEATURE_NAMES,
            "f2_selected": F2_SELECTED_FEATURE_NAMES,
            "f3": F3_FEATURE_NAMES,
        }[stage_normalized]
    else:
        raise ValueError(f"Unsupported scorer feature stage: {stage}")

    # Warm-up and terminal-label rows remain in the master timeline so date
    # positions stay meaningful; they are excluded only through this shared
    # mask when each temporal bundle is written.
    forward_return, forward_rank = build_forward_labels(close, horizon=horizon)
    valid_rows = (
        np.isfinite(features).all(axis=(1, 2))
        & np.isfinite(forward_return).all(axis=1)
        & np.isfinite(forward_rank).all(axis=1)
    )

    return {
        "features": features,
        "forward_return": forward_return,
        "forward_rank": forward_rank,
        "timestamps": timestamps.dt.strftime("%Y-%m-%d").to_numpy(dtype="U10"),
        "valid_rows": valid_rows,
        "asset_indices": np.asarray(indices, dtype=np.int32),
        "feature_names": np.asarray(feature_names, dtype="U64"),
    }


def build_f0_dataset(frame: pd.DataFrame, horizon: int = 5) -> dict[str, np.ndarray]:
    """Backward-compatible shorthand for the F0 full-timeline dataset."""
    return build_scorer_dataset(frame, stage="f0", horizon=horizon)


def _load_tickers(mapping_path: Path, asset_indices: np.ndarray) -> np.ndarray:
    """Read human-readable tickers in exactly the scorer tensor's asset order."""
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    tickers = [
        mapping["assets"][f"asset_{int(index)}"]["ticker"]
        for index in asset_indices
    ]
    return np.asarray(tickers, dtype="U32")


def _split_mask(timestamps: np.ndarray, split_frame: pd.DataFrame) -> np.ndarray:
    """Mark master-timeline rows belonging to one externally defined split."""
    split_dates = set(split_frame["timestamp"].astype(str))
    return np.asarray([timestamp in split_dates for timestamp in timestamps], dtype=bool)


def validate_forward_label_boundaries(
    timestamps: np.ndarray,
    split_frames: dict[str, pd.DataFrame],
    horizon: int,
) -> dict[str, dict[str, str | int | None]]:
    """Ensure no forward label crosses into the next temporal split.

    Example: with a five-day label, a train feature date on Friday whose label
    ends next Thursday must not be retained if validation starts on Tuesday.
    The four intervening dates may be an explicit embargo gap, but no train
    label may use a validation outcome.  Returned metadata records this rule
    for the audit report and ``feature_spec.json``.
    """
    if horizon <= 0:
        raise ValueError("horizon must be positive.")
    timestamp_to_index = {
        str(timestamp): index for index, timestamp in enumerate(timestamps)
    }
    ordered_splits = ("train", "valid", "test")
    metadata: dict[str, dict[str, str | int | None]] = {}
    for split_index, split_name in enumerate(ordered_splits):
        split_dates = split_frames[split_name]["timestamp"].astype(str).tolist()
        if not split_dates:
            raise ValueError(f"{split_name} split must not be empty.")
        positions = np.asarray(
            [timestamp_to_index[date] for date in split_dates],
            dtype=np.int64,
        )
        last_feature_position = int(positions[-1])
        label_end_position = last_feature_position + horizon
        label_end = (
            str(timestamps[label_end_position])
            if label_end_position < len(timestamps)
            else None
        )

        next_split_start = None
        embargo_rows = None
        # Test the *last* feature date; all earlier dates finish no later.  An
        # embargo exists when the next split starts more than one row later.
        if split_index + 1 < len(ordered_splits):
            next_name = ordered_splits[split_index + 1]
            next_split_start = str(
                split_frames[next_name]["timestamp"].astype(str).iloc[0]
            )
            next_position = timestamp_to_index[next_split_start]
            embargo_rows = int(next_position - last_feature_position - 1)
            if label_end_position >= next_position:
                raise ValueError(
                    f"{split_name} forward labels cross into {next_name}: "
                    f"last feature date={split_dates[-1]}, "
                    f"label end={label_end}, next split starts={next_split_start}."
                )
        metadata[split_name] = {
            "last_split_date": split_dates[-1],
            "last_label_end_date": label_end,
            "next_split_start": next_split_start,
            "embargo_rows": embargo_rows,
        }
    return metadata


def write_scorer_bundle(
    source_dir: Path,
    out_dir: Path,
    stage: str = "f0",
    horizon: int = 5,
) -> dict:
    """Write leakage-safe train/validation/test NPZ bundles and an audit report.

    Each ``*.npz`` keeps X, both labels, dates, asset indices, tickers, feature
    names, and horizon together.  This is intentional provenance: downstream
    scorer training cannot silently detach a feature matrix from the labels or
    asset ordering that gave it meaning.
    """
    master = pd.read_csv(source_dir / "all_data.csv")
    dataset = build_scorer_dataset(master, stage=stage, horizon=horizon)
    tickers = _load_tickers(source_dir / "ticker_mapping.json", dataset["asset_indices"])
    stage_name = stage.upper()

    out_dir.mkdir(parents=True, exist_ok=True)
    # Split CSVs provide only approved dates.  We do not infer a split from a
    # percentage of rows, because the project treats its temporal partitions as
    # an explicit experimental protocol.
    split_frames = {
        split_name: pd.read_csv(
            source_dir / f"{split_name}.csv",
            usecols=["timestamp"],
        )
        for split_name in ("train", "valid", "test")
    }
    label_boundaries = validate_forward_label_boundaries(
        dataset["timestamps"],
        split_frames,
        horizon,
    )
    split_summary: dict[str, dict] = {}
    for split_name in ("train", "valid", "test"):
        split_frame = split_frames[split_name]
        mask = _split_mask(dataset["timestamps"], split_frame) & dataset["valid_rows"]
        split_timestamps = dataset["timestamps"][mask]
        if split_timestamps.size == 0:
            raise ValueError(f"No valid scorer rows were available for {split_name}.")

        # Bundle feature, target, asset order, and timestamps together so a
        # downstream scorer cannot accidentally reorder the cross-section.
        np.savez_compressed(
            out_dir / f"{split_name}.npz",
            X=dataset["features"][mask],
            y_return=dataset["forward_return"][mask],
            y_rank=dataset["forward_rank"][mask],
            timestamps=split_timestamps,
            asset_indices=dataset["asset_indices"],
            tickers=tickers,
            feature_names=dataset["feature_names"],
            horizon=np.asarray(horizon, dtype=np.int32),
        )
        split_summary[split_name] = {
            "rows": int(mask.sum()),
            "start": str(split_timestamps[0]),
            "end": str(split_timestamps[-1]),
            "rows_removed_for_warmup_or_label": int(len(split_frame) - mask.sum()),
            **label_boundaries[split_name],
        }

    valid_features = dataset["features"][dataset["valid_rows"]]
    valid_returns = dataset["forward_return"][dataset["valid_rows"]]
    normalization_description = "per-date cross-sectional average rank scaled to [-1, 1]"
    if stage_name in {"F2", "F2_SELECTED", "F3"}:
        normalization_description = (
            "F0/F1 stock features use per-date cross-sectional ranks in [-1, 1]. "
            "F2 macro states use causal 252-day z-scores clipped to [-3, 3], "
            "scaled to [-1, 1], and interacted with F1 stock signals. "
            "F3 adds causal cross-sectional ranks of residual momentum, "
            "correlation, PCA loading, downside volatility, and volume stability."
        )
    # ``feature_spec.json`` is a small human/audit-readable companion to binary
    # NPZ arrays: it documents data ranges, timing policy, and rows lost to
    # necessary warm-up/forward-label unavailability.
    report = {
        "source_dir": str(source_dir),
        "output_dir": str(out_dir),
        "stage": stage_name,
        "feature_names": dataset["feature_names"].tolist(),
        "feature_count": int(len(dataset["feature_names"])),
        "asset_count": int(len(dataset["asset_indices"])),
        "label": f"{horizon}-trading-day forward simple return and cross-sectional rank",
        "normalization": normalization_description,
        "no_lookahead": (
            "Features at t use OHLCV at or before t. Labels use close[t+horizon]/close[t]-1."
        ),
        "label_boundary_policy": (
            "Forward labels must end before the next temporal split. "
            "They may end inside the explicit embargo gap."
        ),
        "splits": split_summary,
        "quality": {
            "feature_nan_count_after_filter": int(np.isnan(valid_features).sum()),
            "label_nan_count_after_filter": int(np.isnan(valid_returns).sum()),
            "feature_min": float(valid_features.min()),
            "feature_max": float(valid_features.max()),
            "forward_return_min": float(valid_returns.min()),
            "forward_return_max": float(valid_returns.max()),
        },
    }
    (out_dir / "feature_spec.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def write_f0_bundle(
    source_dir: Path,
    out_dir: Path,
    horizon: int = 5,
) -> dict:
    """Backward-compatible shorthand for writing an F0 scorer bundle."""
    return write_scorer_bundle(source_dir, out_dir, stage="f0", horizon=horizon)


def parse_args() -> argparse.Namespace:
    """Define the command-line interface for reproducible dataset generation."""
    parser = argparse.ArgumentParser(description="Prepare incremental stock-scorer feature data.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("data/market_2015_2025"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/scorer_f0"),
    )
    parser.add_argument(
        "--stage",
        choices=["f0", "f1", "f2", "f2_selected", "f3"],
        default="f0",
    )
    parser.add_argument("--horizon", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    """Run the selected feature-stage preparation and print its audit report."""
    args = parse_args()
    report = write_scorer_bundle(
        args.source_dir,
        args.out_dir,
        stage=args.stage,
        horizon=args.horizon,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
