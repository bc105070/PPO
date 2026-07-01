from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PACKAGE_PARENT = Path(__file__).resolve().parents[2]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from fppo.data import load_aligned_selection_scores
from fppo.supervised_scorer import SupervisedStockScorer, evaluate_scores, train_ridge


def test_perfect_scores_produce_positive_ic_and_spread() -> None:
    returns = np.asarray(
        [
            [-0.05, -0.02, 0.00, 0.02, 0.05],
            [-0.04, -0.01, 0.01, 0.03, 0.06],
        ],
        dtype=np.float32,
    )
    metrics, daily = evaluate_scores(
        scores=returns.copy(),
        forward_returns=returns,
        timestamps=np.asarray(["2024-01-01", "2024-01-08"]),
        horizon=1,
        topk=1,
        one_way_cost_bps=0.0,
    )

    assert metrics["pearson_ic_mean"] > 0.999
    assert metrics["rank_ic_mean"] > 0.999
    assert metrics["gross_top_bottom_spread_mean"] > 0.0
    assert np.all(daily["rank_ic"] > 0.999)


def test_turnover_cost_reduces_spread() -> None:
    scores = np.asarray([[2.0, 1.0, -1.0, -2.0], [-2.0, -1.0, 1.0, 2.0]])
    returns = np.asarray([[0.04, 0.01, -0.01, -0.03], [-0.03, -0.01, 0.01, 0.04]])
    metrics, _ = evaluate_scores(
        scores=scores,
        forward_returns=returns,
        timestamps=np.asarray(["2024-01-01", "2024-01-02"]),
        horizon=1,
        topk=1,
        one_way_cost_bps=10.0,
    )

    assert metrics["mean_one_way_turnover"] > 0.0
    assert (
        metrics["after_cost_top_bottom_spread_mean"]
        < metrics["gross_top_bottom_spread_mean"]
    )


def test_external_selection_scores_align_by_timestamp(tmp_path: Path) -> None:
    market_path = tmp_path / "market.csv"
    pd.DataFrame(
        {
            "timestamp": ["2024-01-02", "2024-01-03"],
            "asset_0_close": [1.0, 1.1],
            "asset_1_close": [2.0, 2.1],
        }
    ).to_csv(market_path, index=False)
    score_path = tmp_path / "scores.npz"
    np.savez_compressed(
        score_path,
        timestamps=np.asarray(["2024-01-03", "2024-01-02"]),
        ridge=np.asarray([[0.3, -0.3], [0.1, -0.1]], dtype=np.float32),
    )

    aligned = load_aligned_selection_scores(
        market_path,
        score_path,
        "ridge",
        asset_count=2,
        lag=0,
    )

    np.testing.assert_allclose(aligned[0], [0.1, -0.1])
    np.testing.assert_allclose(aligned[1], [0.3, -0.3])


def test_external_selection_scores_are_lagged_before_execution(tmp_path: Path) -> None:
    market_path = tmp_path / "market.csv"
    pd.DataFrame(
        {
            "timestamp": ["2024-01-02", "2024-01-03", "2024-01-04"],
            "asset_0_close": [1.0, 1.1, 1.2],
        }
    ).to_csv(market_path, index=False)
    score_path = tmp_path / "scores.npz"
    np.savez_compressed(
        score_path,
        timestamps=np.asarray(["2024-01-02", "2024-01-03", "2024-01-04"]),
        ridge=np.asarray([[0.1], [0.2], [0.3]], dtype=np.float32),
    )

    aligned = load_aligned_selection_scores(
        market_path,
        score_path,
        "ridge",
        asset_count=1,
        lag=1,
    )

    np.testing.assert_allclose(aligned[:, 0], [0.0, 0.1, 0.2])


def test_external_selection_scores_reject_mismatched_asset_order(
    tmp_path: Path,
) -> None:
    market_path = tmp_path / "market.csv"
    pd.DataFrame(
        {
            "timestamp": ["2024-01-02", "2024-01-03"],
            "asset_0_close": [1.0, 1.1],
            "asset_1_close": [2.0, 2.1],
        }
    ).to_csv(market_path, index=False)
    score_path = tmp_path / "scores.npz"
    np.savez_compressed(
        score_path,
        timestamps=np.asarray(["2024-01-02", "2024-01-03"]),
        ridge=np.asarray([[0.1, -0.1], [0.2, -0.2]], dtype=np.float32),
        ppo_asset_indices=np.asarray([1, 0], dtype=np.int32),
    )

    with np.testing.assert_raises_regex(ValueError, "asset order"):
        load_aligned_selection_scores(
            market_path,
            score_path,
            "ridge",
            asset_count=2,
            lag=1,
        )


def test_supervised_scorer_output_shape() -> None:
    model = SupervisedStockScorer(feature_dim=6, hidden_1=8, hidden_2=4)
    output = model(torch.randn(15, 6))
    assert output.shape == (15,)


def test_ridge_can_train_directly_on_rank_target() -> None:
    features = np.asarray(
        [
            [[-1.0], [0.0], [1.0]],
            [[-0.8], [0.1], [0.9]],
        ],
        dtype=np.float32,
    )
    rank_target = features[..., 0].copy()
    split = {
        "X": features,
        "y_return": -rank_target,
        "y_rank": rank_target,
    }
    _, scores = train_ridge(split, split, alpha=0.0, target_key="y_rank")
    assert np.corrcoef(scores.reshape(-1), rank_target.reshape(-1))[0, 1] > 0.999
