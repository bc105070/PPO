from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


FEATURE_NAMES = [
    "reversal_1d_rank",
    "momentum_5d_rank",
    "momentum_20d_rank",
    "volatility_20d_rank",
    "range_20d_rank",
    "volume_shock_20d_rank",
]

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
    columns = [f"asset_{index}_{field}" for index in indices]
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns for {field}: {missing}")
    return frame.loc[:, columns].to_numpy(dtype=np.float64)


def cross_sectional_rank(values: np.ndarray) -> np.ndarray:
    """Average-rank each date across assets and scale the result to [-1, 1]."""
    if values.ndim != 2:
        raise ValueError(f"Expected [time, asset] values, got shape {values.shape}.")
    ranked = pd.DataFrame(values).rank(axis=1, method="average").to_numpy(dtype=np.float64)
    counts = np.isfinite(values).sum(axis=1, keepdims=True).astype(np.float64)
    denominator = np.maximum(counts - 1.0, 1.0)
    normalized = 2.0 * (ranked - 1.0) / denominator - 1.0
    normalized = np.where(counts <= 1.0, 0.0, normalized)
    normalized[~np.isfinite(values)] = np.nan
    return normalized.astype(np.float32)


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    return (
        pd.DataFrame(values)
        .rolling(window=window, min_periods=window)
        .mean()
        .to_numpy(dtype=np.float64)
    )


def _rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    return (
        pd.DataFrame(values)
        .rolling(window=window, min_periods=window)
        .std(ddof=0)
        .to_numpy(dtype=np.float64)
    )


def _rolling_zscore_1d(values: np.ndarray, window: int = 252) -> np.ndarray:
    series = pd.Series(values, dtype=np.float64)
    mean = series.rolling(window, min_periods=window).mean()
    std = series.rolling(window, min_periods=window).std(ddof=0)
    return ((series - mean) / std.where(std > 1e-12)).to_numpy(dtype=np.float64)


def _rolling_beta(
    asset_returns: np.ndarray,
    market_returns: np.ndarray,
    window: int = 60,
) -> np.ndarray:
    if asset_returns.ndim != 2 or market_returns.ndim != 1:
        raise ValueError("Expected asset returns [time, asset] and market returns [time].")
    if asset_returns.shape[0] != market_returns.shape[0]:
        raise ValueError("Asset and market return timelines must match.")

    asset_frame = pd.DataFrame(asset_returns)
    market_series = pd.Series(market_returns)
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
    """Build the six causal F0 features as [time, asset, feature]."""
    if not (close.shape == high.shape == low.shape == volume.shape):
        raise ValueError("OHLCV matrices must have identical shapes.")
    if close.ndim != 2:
        raise ValueError(f"Expected [time, asset] OHLCV matrices, got {close.shape}.")

    returns_1d = np.full_like(close, np.nan, dtype=np.float64)
    returns_1d[1:] = close[1:] / close[:-1] - 1.0

    momentum_5d = np.full_like(close, np.nan, dtype=np.float64)
    momentum_5d[5:] = close[5:] / close[:-5] - 1.0

    momentum_20d = np.full_like(close, np.nan, dtype=np.float64)
    momentum_20d[20:] = close[20:] / close[:-20] - 1.0

    volatility_20d = _rolling_std(returns_1d, 20)
    intraday_range = (high - low) / np.maximum(close, 1e-12)
    range_20d = _rolling_mean(intraday_range, 20)

    log_volume = np.log1p(np.maximum(volume, 0.0))
    volume_shock = log_volume - _rolling_mean(log_volume, 20)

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
    """Append beta-adjusted five-day strength and rolling market beta to F0."""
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
    """Append six compact macro-regime interactions to F1."""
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
    """Compute causal average correlation and first PCA loading per asset."""
    timeline, asset_count = asset_returns.shape
    average_correlation = np.full_like(asset_returns, np.nan, dtype=np.float64)
    first_loading = np.full_like(asset_returns, np.nan, dtype=np.float64)
    for end in range(window - 1, timeline):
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
        # Fix the arbitrary eigenvector sign using the broad-market direction.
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
    """Append compact causal cross-asset risk and residual features."""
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
    if horizon <= 0:
        raise ValueError("horizon must be positive.")
    if close.ndim != 2:
        raise ValueError(f"Expected [time, asset] close matrix, got {close.shape}.")

    forward_return = np.full_like(close, np.nan, dtype=np.float64)
    forward_return[:-horizon] = close[horizon:] / close[:-horizon] - 1.0
    forward_rank = cross_sectional_rank(forward_return)
    return forward_return.astype(np.float32), forward_rank


def build_scorer_dataset(
    frame: pd.DataFrame,
    stage: str = "f0",
    horizon: int = 5,
) -> dict[str, np.ndarray]:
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
    return build_scorer_dataset(frame, stage="f0", horizon=horizon)


def _load_tickers(mapping_path: Path, asset_indices: np.ndarray) -> np.ndarray:
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    tickers = [
        mapping["assets"][f"asset_{int(index)}"]["ticker"]
        for index in asset_indices
    ]
    return np.asarray(tickers, dtype="U32")


def _split_mask(timestamps: np.ndarray, split_frame: pd.DataFrame) -> np.ndarray:
    split_dates = set(split_frame["timestamp"].astype(str))
    return np.asarray([timestamp in split_dates for timestamp in timestamps], dtype=bool)


def validate_forward_label_boundaries(
    timestamps: np.ndarray,
    split_frames: dict[str, pd.DataFrame],
    horizon: int,
) -> dict[str, dict[str, str | int | None]]:
    """Ensure forward labels finish before the next temporal split."""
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
    master = pd.read_csv(source_dir / "all_data.csv")
    dataset = build_scorer_dataset(master, stage=stage, horizon=horizon)
    tickers = _load_tickers(source_dir / "ticker_mapping.json", dataset["asset_indices"])
    stage_name = stage.upper()

    out_dir.mkdir(parents=True, exist_ok=True)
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
    return write_scorer_bundle(source_dir, out_dir, stage="f0", horizon=horizon)


def parse_args() -> argparse.Namespace:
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
