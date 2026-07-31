from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .prepare_scorer_data import _asset_indices, _matrix, cross_sectional_rank


DEFAULT_MODEL_ID = "google/timesfm-2.5-200m-transformers"


@dataclass
class TimesFMScorerConfig:
    model_id: str = DEFAULT_MODEL_ID
    context_len: int = 256
    forecast_horizon: int = 5
    batch_size: int = 8
    device: str = "cpu"
    dtype: str = "float32"
    start_date: str | None = None
    end_date: str | None = None
    max_dates: int | None = None
    asset_limit: int | None = None
    include_hidden: bool = True
    dry_run: bool = False
    progress_every: int = 25


def _ppo_asset_indices(columns: list[str]) -> np.ndarray:
    ppo_close_columns = sorted(
        column
        for column in columns
        if column.startswith("asset_") and column.endswith("_close")
    )
    if not ppo_close_columns:
        raise ValueError("No PPO asset close columns were found.")
    return np.asarray(
        [int(column.split("_")[1]) for column in ppo_close_columns],
        dtype=np.int32,
    )


def _rank_or_zero(values: np.ndarray, available: np.ndarray) -> np.ndarray:
    ranked = np.zeros_like(values, dtype=np.float32)
    if np.any(available):
        ranked[available] = cross_sectional_rank(values[available])
    return ranked


def _rank_available_assets(values: np.ndarray, available: np.ndarray) -> np.ndarray:
    ranked = np.zeros_like(values, dtype=np.float32)
    for t in np.flatnonzero(available.any(axis=1)):
        row_available = available[t]
        if row_available.sum() >= 2:
            ranked[t, row_available] = cross_sectional_rank(values[t, row_available][None, :])[0]
    return ranked


def _date_mask(
    timestamps: np.ndarray,
    context_len: int,
    start_date: str | None,
    end_date: str | None,
    max_dates: int | None,
) -> np.ndarray:
    mask = np.arange(len(timestamps)) >= max(context_len - 1, 0)
    if start_date is not None:
        mask &= timestamps >= start_date
    if end_date is not None:
        mask &= timestamps <= end_date
    indices = np.flatnonzero(mask)
    if max_dates is not None:
        indices = indices[: max(0, int(max_dates))]
    selected = np.zeros(len(timestamps), dtype=bool)
    selected[indices] = True
    return selected


def _normalise_hidden(hidden: Any) -> np.ndarray | None:
    if hidden is None:
        return None
    if isinstance(hidden, (tuple, list)):
        if not hidden:
            return None
        hidden = hidden[-1]
    if not torch.is_tensor(hidden):
        return None
    hidden_np = hidden.detach().float().cpu().numpy()
    if hidden_np.ndim == 3:
        return hidden_np[:, -1, :]
    if hidden_np.ndim == 2:
        return hidden_np
    return None


def _score_hidden_projection(
    hidden_vectors: np.ndarray,
    forecast_returns: np.ndarray,
    available: np.ndarray,
) -> np.ndarray:
    scores = np.zeros(forecast_returns.shape, dtype=np.float32)
    for t in np.flatnonzero(available):
        vectors = hidden_vectors[t]
        row_available = np.isfinite(vectors).all(axis=-1)
        if row_available.sum() < 2:
            continue
        centered = vectors[row_available] - vectors[row_available].mean(axis=0, keepdims=True)
        try:
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
        except np.linalg.LinAlgError:
            continue
        projection = centered @ vh[0]
        returns = forecast_returns[t, row_available]
        if np.isfinite(returns).sum() >= 2 and np.corrcoef(projection, returns)[0, 1] < 0:
            projection = -projection
        scores[t, row_available] = cross_sectional_rank(projection[None, :])[0]
    return scores.astype(np.float32)


def _score_hidden_projection_row(
    vectors: np.ndarray,
    forecast_returns: np.ndarray,
    row_available: np.ndarray,
) -> np.ndarray:
    scores = np.zeros(forecast_returns.shape, dtype=np.float32)
    if row_available.sum() < 2:
        return scores
    centered = vectors[row_available] - vectors[row_available].mean(axis=0, keepdims=True)
    try:
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return scores
    projection = centered @ vh[0]
    returns = forecast_returns[row_available]
    if np.isfinite(returns).sum() >= 2 and np.corrcoef(projection, returns)[0, 1] < 0:
        projection = -projection
    scores[row_available] = cross_sectional_rank(projection[None, :])[0]
    return scores


def _load_timesfm_model(model_id: str, device: str, dtype_name: str):
    try:
        from transformers import TimesFm2_5ModelForPrediction
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            "TimesFM requires the optional Hugging Face Transformers dependency. "
            "Install it in a separate environment first, for example: "
            "python -m pip install 'transformers>=4.56' huggingface_hub accelerate. "
            f"Original import error: {exc}"
        ) from exc

    dtype = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }.get(dtype_name)
    if dtype is None:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    model = TimesFm2_5ModelForPrediction.from_pretrained(model_id)
    return model.to(device=device, dtype=dtype).eval()


def _predict_batch(
    model,
    past_values: list[torch.Tensor],
    cfg: TimesFMScorerConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    kwargs = {
        "past_values": past_values,
        "forecast_context_len": cfg.context_len,
    }
    if cfg.include_hidden:
        kwargs["output_hidden_states"] = True
    try:
        outputs = model(**kwargs)
    except TypeError:
        kwargs.pop("output_hidden_states", None)
        outputs = model(**kwargs)

    mean_predictions = outputs.mean_predictions.detach().float().cpu().numpy()
    if mean_predictions.ndim == 1:
        mean_predictions = mean_predictions[:, None]
    final_mean = mean_predictions[:, min(cfg.forecast_horizon, mean_predictions.shape[1]) - 1]

    full_predictions = getattr(outputs, "full_predictions", None)
    uncertainty = np.zeros(final_mean.shape, dtype=np.float32)
    if full_predictions is not None:
        full_np = full_predictions.detach().float().cpu().numpy()
        if full_np.ndim >= 3:
            final_full = full_np[:, min(cfg.forecast_horizon, full_np.shape[1]) - 1]
            uncertainty = np.nanstd(final_full, axis=tuple(range(1, final_full.ndim))).astype(np.float32)

    hidden = _normalise_hidden(getattr(outputs, "hidden_states", None))
    return final_mean.astype(np.float32), uncertainty, hidden


def build_timesfm_score_bundle(
    source_dir: Path,
    out_path: Path,
    cfg: TimesFMScorerConfig,
) -> dict[str, object]:
    frame = pd.read_csv(source_dir / "all_data.csv")
    indices = _asset_indices(frame.columns)
    close = _matrix(frame, indices, "close").astype(np.float64)
    if not np.isfinite(close).all() or np.any(close <= 0.0):
        raise ValueError("TimesFM scorer requires finite, positive close prices.")

    timestamps = (
        pd.to_datetime(frame["timestamp"], errors="raise")
        .dt.strftime("%Y-%m-%d")
        .to_numpy(dtype="U10")
    )
    ppo_asset_indices = _ppo_asset_indices(list(frame.columns))
    if sorted(ppo_asset_indices.tolist()) != list(range(close.shape[1])):
        raise ValueError("PPO asset columns do not match the TimesFM asset universe.")

    date_available = _date_mask(
        timestamps,
        cfg.context_len,
        cfg.start_date,
        cfg.end_date,
        cfg.max_dates,
    )
    asset_indices = np.arange(close.shape[1])
    if cfg.asset_limit is not None:
        asset_indices = asset_indices[: max(0, int(cfg.asset_limit))]

    forecast_return = np.zeros(close.shape, dtype=np.float32)
    uncertainty = np.zeros(close.shape, dtype=np.float32)
    available = np.zeros(close.shape, dtype=bool)
    hidden_projection_score = np.zeros(close.shape, dtype=np.float32)
    hidden_seen = False
    hidden_dim: int | None = None

    log_close = np.log(close).astype(np.float32)
    model = None if cfg.dry_run else _load_timesfm_model(cfg.model_id, cfg.device, cfg.dtype)

    selected_dates = np.flatnonzero(date_available)
    for date_number, t in enumerate(selected_dates, start=1):
        if cfg.progress_every > 0 and (
            date_number == 1
            or date_number == len(selected_dates)
            or date_number % cfg.progress_every == 0
        ):
            print(
                f"[TimesFM] {date_number}/{len(selected_dates)} dates: {timestamps[t]}",
                flush=True,
            )
        start = t + 1 - cfg.context_len
        date_hidden: np.ndarray | None = None
        date_hidden_assets: list[int] = []
        for asset_start in range(0, len(asset_indices), cfg.batch_size):
            batch_assets = asset_indices[asset_start : asset_start + cfg.batch_size]
            pending = [
                (
                    t,
                    int(asset),
                    torch.from_numpy(log_close[start : t + 1, asset]).to(cfg.device),
                )
                for asset in batch_assets
            ]
            hidden = _flush_batch(
                pending,
                model,
                cfg,
                log_close,
                forecast_return,
                uncertainty,
                available,
            )
            if hidden is not None:
                hidden_seen = True
                hidden_dim = int(hidden.shape[-1])
                if date_hidden is None:
                    date_hidden = np.full((close.shape[1], hidden_dim), np.nan, dtype=np.float32)
                for row, asset in enumerate(batch_assets):
                    date_hidden[int(asset)] = hidden[row]
                    date_hidden_assets.append(int(asset))
        if date_hidden is not None:
            row_available = np.zeros(close.shape[1], dtype=bool)
            row_available[date_hidden_assets] = True
            hidden_projection_score[t] = _score_hidden_projection_row(
                date_hidden,
                forecast_return[t],
                row_available,
            )

    row_available = available.any(axis=1)
    forecast_rank = _rank_available_assets(forecast_return, available)
    uncertainty_rank = _rank_available_assets(-uncertainty, available)
    risk_adjusted_raw = forecast_return / (uncertainty + 1e-6)
    risk_adjusted_score = _rank_available_assets(risk_adjusted_raw, available)
    timesfm_composite = (
        0.70 * forecast_rank
        + 0.20 * risk_adjusted_score
        + 0.10 * hidden_projection_score
    ).astype(np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        timestamps=timestamps,
        timesfm_forecast_rank=forecast_rank[:, ppo_asset_indices],
        timesfm_uncertainty_rank=uncertainty_rank[:, ppo_asset_indices],
        timesfm_risk_adjusted= risk_adjusted_score[:, ppo_asset_indices],
        timesfm_hidden_projection=hidden_projection_score[:, ppo_asset_indices],
        timesfm_composite=timesfm_composite[:, ppo_asset_indices],
        timesfm_forecast_return=forecast_return[:, ppo_asset_indices],
        timesfm_uncertainty=uncertainty[:, ppo_asset_indices],
        timesfm_available=available[:, ppo_asset_indices],
        ppo_asset_indices=ppo_asset_indices,
    )
    summary = {
        "source_dir": str(source_dir),
        "out_path": str(out_path),
        "config": asdict(cfg),
        "rows": int(len(timestamps)),
        "assets": int(close.shape[1]),
        "computed_dates": int(row_available.sum()),
        "computed_asset_predictions": int(available.sum()),
        "first_computed_date": str(timestamps[np.flatnonzero(row_available)[0]]) if row_available.any() else None,
        "last_computed_date": str(timestamps[np.flatnonzero(row_available)[-1]]) if row_available.any() else None,
        "hidden_representation_available": hidden_seen,
        "hidden_dim": hidden_dim,
        "score_keys": [
            "timesfm_forecast_rank",
            "timesfm_uncertainty_rank",
            "timesfm_risk_adjusted",
            "timesfm_hidden_projection",
            "timesfm_composite",
        ],
        "no_lookahead": (
            "Each score at date t uses only log close values through date t. "
            "Use selection_score_lag=1 when feeding this bundle to PPO."
        ),
    }
    out_path.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _flush_batch(
    pending: list[tuple[int, int, torch.Tensor]],
    model,
    cfg: TimesFMScorerConfig,
    log_close: np.ndarray,
    forecast_return: np.ndarray,
    uncertainty: np.ndarray,
    available: np.ndarray,
) -> np.ndarray | None:
    if cfg.dry_run:
        final_log = np.asarray([series[-1].detach().cpu().item() for _, _, series in pending], dtype=np.float32)
        sigma = np.zeros(len(pending), dtype=np.float32)
        hidden = None
    else:
        final_log, sigma, hidden = _predict_batch(
            model,
            [series for _, _, series in pending],
            cfg,
        )

    for i, (t, asset, _) in enumerate(pending):
        forecast_return[t, asset] = np.exp(final_log[i] - log_close[t, asset]) - 1.0
        uncertainty[t, asset] = sigma[i]
        available[t, asset] = True

    return hidden


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build an isolated TimesFM selection-score bundle for PPO experiments."
    )
    parser.add_argument("--source-dir", type=Path, default=Path("data/market_2015_2025"))
    parser.add_argument("--out-path", type=Path, default=Path("data/timesfm_selection_scores.npz"))
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--context-len", type=int, default=256)
    parser.add_argument("--forecast-horizon", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")
    parser.add_argument("--max-dates", type=int)
    parser.add_argument("--asset-limit", type=int)
    parser.add_argument("--no-hidden", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--progress-every", type=int, default=25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TimesFMScorerConfig(
        model_id=args.model_id,
        context_len=args.context_len,
        forecast_horizon=args.forecast_horizon,
        batch_size=args.batch_size,
        device=args.device,
        dtype=args.dtype,
        start_date=args.start_date,
        end_date=args.end_date,
        max_dates=args.max_dates,
        asset_limit=args.asset_limit,
        include_hidden=not args.no_hidden,
        dry_run=args.dry_run,
        progress_every=args.progress_every,
    )
    summary = build_timesfm_score_bundle(args.source_dir, args.out_path, cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
