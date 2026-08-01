from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PACKAGE_PARENT = Path(__file__).resolve().parents[2]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from fppo.temporal_scorer import (
    TemporalDateDataset,
    TemporalScorerConfig,
    TemporalStockScorer,
    build_temporal_sequence_features,
    ranking_loss,
)


def _market_frame(rows: int = 90, assets: int = 3) -> pd.DataFrame:
    dates = pd.bdate_range("2020-01-01", periods=rows)
    frame = pd.DataFrame({"timestamp": dates.strftime("%Y-%m-%d")})
    market = 100.0 + np.arange(rows, dtype=float) * 0.2
    frame["macro_^GSPC_close"] = market
    for asset in range(assets):
        trend = np.arange(rows, dtype=float) * (asset + 1) * 0.1
        close = 100.0 + trend + np.sin(np.arange(rows) / 5.0 + asset)
        frame[f"asset_{asset}_open"] = close * 0.999
        frame[f"asset_{asset}_high"] = close * 1.01
        frame[f"asset_{asset}_low"] = close * 0.99
        frame[f"asset_{asset}_close"] = close
        frame[f"asset_{asset}_volume"] = 1_000_000.0 + trend * 1000.0
    return frame


def test_temporal_features_do_not_change_when_future_data_changes() -> None:
    frame = _market_frame()
    changed = frame.copy()
    cutoff = 70
    future_rows = changed.index > cutoff
    future_columns = [
        column
        for column in changed.columns
        if column.endswith(("_open", "_high", "_low", "_close", "_volume"))
    ]
    changed.loc[future_rows, future_columns] *= 2.0

    original_features, _ = build_temporal_sequence_features(frame)
    changed_features, _ = build_temporal_sequence_features(changed)

    np.testing.assert_allclose(
        original_features[: cutoff + 1],
        changed_features[: cutoff + 1],
        equal_nan=True,
    )


def test_temporal_dataset_window_ends_at_current_timestamp() -> None:
    features = np.arange(40 * 2 * 3, dtype=np.float32).reshape(40, 2, 3)
    timestamps = np.asarray(
        pd.bdate_range("2020-01-01", periods=40).strftime("%Y-%m-%d")
    )
    split = {
        "timestamps": timestamps[[30]],
        "X": np.zeros((1, 2, 4), dtype=np.float32),
        "y_rank": np.zeros((1, 2), dtype=np.float32),
    }
    dataset = TemporalDateDataset(features, timestamps, split, sequence_length=5)

    sequences, _, _ = dataset[0]

    np.testing.assert_array_equal(
        sequences.numpy(),
        np.transpose(features[26:31], (1, 0, 2)),
    )


def test_temporal_scorer_outputs_one_score_per_asset() -> None:
    cfg = TemporalScorerConfig(
        sequence_length=20,
        patch_len=5,
        d_model=16,
        n_heads=4,
        n_layers=1,
        head_hidden=8,
    )
    model = TemporalStockScorer(
        encoder_type="patchtst",
        sequence_feature_dim=5,
        static_feature_dim=10,
        cfg=cfg,
    )

    scores = model(
        torch.randn(3, 4, 20, 5),
        torch.randn(3, 4, 10),
    )

    assert scores.shape == (3, 4)


def test_ranking_loss_prefers_correct_cross_sectional_order() -> None:
    target = torch.tensor([[-1.0, -0.5, 0.5, 1.0]])
    correct = target.clone()
    reversed_scores = -target

    correct_loss, _, _ = ranking_loss(correct, target, regression_weight=0.2)
    reversed_loss, _, _ = ranking_loss(
        reversed_scores,
        target,
        regression_weight=0.2,
    )

    assert correct_loss < reversed_loss
