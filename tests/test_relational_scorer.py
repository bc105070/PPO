from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

PACKAGE_PARENT = Path(__file__).resolve().parents[2]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from fppo.relational_scorer import (  # noqa: E402
    RelationalScorerConfig,
    RelationalStockScorer,
    build_rolling_correlation_relations,
    relational_ranking_loss,
)


def test_rolling_correlation_relations_are_causal() -> None:
    close = np.array(
        [
            [10.0, 20.0, 30.0],
            [11.0, 19.0, 31.0],
            [12.0, 18.0, 32.0],
            [13.0, 17.0, 33.0],
            [14.0, 16.0, 34.0],
            [15.0, 15.0, 35.0],
        ],
        dtype=np.float64,
    )
    changed_future = close.copy()
    changed_future[-1] = [100.0, 1.0, 70.0]

    original = build_rolling_correlation_relations(
        close,
        relation_window=3,
        relation_topk=1,
    )
    modified = build_rolling_correlation_relations(
        changed_future,
        relation_window=3,
        relation_topk=1,
    )

    np.testing.assert_allclose(original[:5], modified[:5])


def test_relation_weights_are_signed_and_abs_normalized() -> None:
    timeline = 12
    alternating = np.array(
        [0.01, -0.01, 0.012, -0.012, 0.009, -0.009, 0.011, -0.011, 0.01, -0.01, 0.012],
        dtype=np.float64,
    )
    returns = np.stack(
        [
            alternating,
            alternating * 0.8,
            -alternating,
            np.linspace(-0.003, 0.003, timeline - 1),
        ],
        axis=1,
    )
    close = np.vstack([np.ones((1, 4)), np.cumprod(1.0 + returns, axis=0)])

    relations = build_rolling_correlation_relations(
        close,
        relation_window=5,
        relation_topk=2,
    )
    row_abs_sum = np.sum(np.abs(relations), axis=2)

    assert np.allclose(np.diagonal(relations, axis1=1, axis2=2), 0.0)
    assert np.nanmax(row_abs_sum) <= 1.0 + 1e-6
    assert np.any(relations < 0.0)


def test_relational_model_outputs_one_score_per_asset() -> None:
    cfg = RelationalScorerConfig(
        tcn_channels=8,
        model_dim=8,
        head_hidden=8,
        dropout=0.0,
    )
    model = RelationalStockScorer(
        sequence_feature_dim=5,
        static_feature_dim=15,
        cfg=cfg,
    )
    scores = model(
        torch.randn(2, 6, 20, 5),
        torch.randn(2, 6, 15),
        torch.randn(2, 6, 6),
    )

    assert scores.shape == (2, 6)


def test_relational_loss_prefers_correct_order() -> None:
    cfg = RelationalScorerConfig(topk=1)
    target = torch.tensor([[-1.0, -0.5, 0.0, 0.5, 1.0]])
    correct = target.clone()
    reversed_scores = -target

    correct_loss, _ = relational_ranking_loss(correct, target, cfg)
    reversed_loss, _ = relational_ranking_loss(reversed_scores, target, cfg)

    assert correct_loss < reversed_loss
