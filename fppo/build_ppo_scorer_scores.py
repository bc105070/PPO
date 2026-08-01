from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .advanced_scorer_ablation import AdvancedScorerConfig, AdvancedStockScorer
from .prepare_scorer_data import (
    _asset_indices,
    _matrix,
    build_f2_selected_features,
    cross_sectional_rank,
)
from .temporal_scorer import build_temporal_sequence_features


def _rank_or_zero(scores: np.ndarray, available: np.ndarray) -> np.ndarray:
    ranked = np.zeros_like(scores, dtype=np.float32)
    if np.any(available):
        ranked[available] = cross_sectional_rank(scores[available])
    return ranked


def _load_tcn(checkpoint_path: Path, static_feature_dim: int) -> tuple[AdvancedStockScorer, AdvancedScorerConfig]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    raw_cfg = payload["config"]
    allowed = {field.name for field in fields(AdvancedScorerConfig)}
    cfg = AdvancedScorerConfig(
        **{key: value for key, value in raw_cfg.items() if key in allowed}
    )
    model = AdvancedStockScorer(
        sequence_feature_dim=5,
        static_feature_dim=static_feature_dim,
        use_attention=False,
        anchored=False,
        cfg=cfg,
    )
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, cfg


@torch.no_grad()
def _predict_tcn_full(
    checkpoint_path: Path,
    sequence_features: np.ndarray,
    static_features: np.ndarray,
    available: np.ndarray,
    batch_dates: int = 32,
) -> np.ndarray:
    model, cfg = _load_tcn(checkpoint_path, static_features.shape[-1])
    indices = np.flatnonzero(available)
    output = np.zeros(static_features.shape[:2], dtype=np.float32)
    for start in range(0, len(indices), batch_dates):
        batch_indices = indices[start : start + batch_dates]
        sequences = np.stack(
            [
                np.transpose(
                    sequence_features[
                        index - cfg.sequence_length + 1 : index + 1
                    ],
                    (1, 0, 2),
                )
                for index in batch_indices
            ],
            axis=0,
        ).astype(np.float32)
        static = static_features[batch_indices].astype(np.float32)
        baseline = np.zeros(static.shape[:2], dtype=np.float32)
        output[batch_indices] = (
            model(
                torch.from_numpy(sequences),
                torch.from_numpy(static),
                torch.from_numpy(baseline),
            )
            .cpu()
            .numpy()
        )
    return output


def build_score_bundle(
    source_dir: Path,
    ridge_path: Path,
    tcn_paths: tuple[Path, ...],
    out_path: Path,
) -> dict[str, object]:
    if not tcn_paths:
        raise ValueError("At least one Portfolio-TCN checkpoint is required.")
    frame = pd.read_csv(source_dir / "all_data.csv")
    indices = _asset_indices(frame.columns)
    static_features = build_f2_selected_features(
        _matrix(frame, indices, "close"),
        _matrix(frame, indices, "high"),
        _matrix(frame, indices, "low"),
        _matrix(frame, indices, "volume"),
        frame["macro_^GSPC_close"].to_numpy(dtype=np.float64),
        frame["macro_^VIX_close"].to_numpy(dtype=np.float64),
        frame["macro_^TNX_close"].to_numpy(dtype=np.float64),
    )
    timestamps = (
        pd.to_datetime(frame["timestamp"], errors="raise")
        .dt.strftime("%Y-%m-%d")
        .to_numpy(dtype="U10")
    )
    sequence_features, sequence_timestamps = build_temporal_sequence_features(frame)
    if not np.array_equal(timestamps, sequence_timestamps):
        raise ValueError("Static and temporal scorer timestamps do not align.")

    static_available = np.isfinite(static_features).all(axis=(1, 2))
    sequence_available = np.zeros(len(frame), dtype=bool)
    sequence_length = AdvancedScorerConfig.sequence_length
    for index in range(sequence_length - 1, len(frame)):
        sequence_available[index] = np.isfinite(
            sequence_features[index - sequence_length + 1 : index + 1]
        ).all()
    available = static_available & sequence_available

    ridge_model = joblib.load(ridge_path)
    ridge_raw = np.zeros(static_features.shape[:2], dtype=np.float32)
    ridge_raw[static_available] = ridge_model.predict(
        static_features[static_available].reshape(-1, static_features.shape[-1])
    ).reshape(-1, static_features.shape[1]).astype(np.float32)
    ridge_scores = _rank_or_zero(ridge_raw, static_available)

    tcn_rank_scores = []
    for checkpoint_path in tcn_paths:
        raw_scores = _predict_tcn_full(
            checkpoint_path,
            sequence_features,
            static_features,
            available,
        )
        tcn_rank_scores.append(_rank_or_zero(raw_scores, available))
    tcn_ensemble = np.mean(tcn_rank_scores, axis=0).astype(np.float32)

    blend_scores = (0.75 * ridge_scores + 0.25 * tcn_ensemble).astype(np.float32)

    ppo_close_columns = sorted(
        column
        for column in frame.columns
        if column.startswith("asset_") and column.endswith("_close")
    )
    ppo_asset_indices = np.asarray(
        [int(column.split("_")[1]) for column in ppo_close_columns],
        dtype=np.int32,
    )
    if sorted(ppo_asset_indices.tolist()) != list(range(static_features.shape[1])):
        raise ValueError("PPO asset columns do not match the scorer asset universe.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        timestamps=timestamps,
        ridge=ridge_scores[:, ppo_asset_indices],
        tcn_ensemble=tcn_ensemble[:, ppo_asset_indices],
        ridge75_tcn25=blend_scores[:, ppo_asset_indices],
        ridge_available=static_available,
        tcn_available=available,
        ppo_asset_indices=ppo_asset_indices,
    )
    summary = {
        "source_dir": str(source_dir),
        "ridge_path": str(ridge_path),
        "tcn_paths": [str(path) for path in tcn_paths],
        "out_path": str(out_path),
        "rows": int(len(timestamps)),
        "assets": int(static_features.shape[1]),
        "ppo_asset_indices": ppo_asset_indices.tolist(),
        "ridge_available_rows": int(static_available.sum()),
        "tcn_available_rows": int(available.sum()),
        "first_ridge_date": str(timestamps[np.flatnonzero(static_available)[0]]),
        "first_tcn_date": str(timestamps[np.flatnonzero(available)[0]]),
        "no_lookahead": (
            "All scores use features and 60-day sequences ending at the current date. "
            "Forward labels are not used during score generation."
        ),
    }
    out_path.with_suffix(".json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build date-aligned Ridge and Portfolio-TCN scores for PPO."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("data/market_2015_2025"),
    )
    parser.add_argument(
        "--ridge-path",
        type=Path,
        default=Path("runs/scorer_advanced_ablation/ridge_f2.joblib"),
    )
    parser.add_argument("--tcn-paths", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--out-path",
        type=Path,
        default=Path("data/ppo_selection_scores.npz"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_score_bundle(
        args.source_dir,
        args.ridge_path,
        tuple(args.tcn_paths),
        args.out_path,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
