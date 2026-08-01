from __future__ import annotations

import sys
from pathlib import Path

import torch

PACKAGE_PARENT = Path(__file__).resolve().parents[2]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from fppo.advanced_scorer_ablation import (
    AdvancedScorerConfig,
    AdvancedStockScorer,
    checkpoint_selection_score,
    soft_portfolio_loss,
    topk_pairwise_loss,
)


def test_topk_pairwise_loss_prefers_correct_tail_order() -> None:
    target = torch.tensor([[-1.0, -0.5, 0.0, 0.5, 1.0]])
    correct = target.clone()
    reversed_scores = -target

    assert topk_pairwise_loss(correct, target, topk=1) < topk_pairwise_loss(
        reversed_scores,
        target,
        topk=1,
    )


def test_anchored_model_outputs_one_score_per_asset() -> None:
    cfg = AdvancedScorerConfig(
        tcn_channels=8,
        model_dim=8,
        attention_heads=2,
        dropout=0.0,
    )
    model = AdvancedStockScorer(
        sequence_feature_dim=5,
        static_feature_dim=15,
        use_attention=True,
        anchored=True,
        cfg=cfg,
    )
    baseline = torch.randn(2, 6)

    scores = model(
        torch.randn(2, 6, 20, 5),
        torch.randn(2, 6, 15),
        baseline,
    )

    assert scores.shape == baseline.shape
    assert torch.max(torch.abs(scores - baseline)) <= cfg.residual_scale + 1e-6


def test_soft_portfolio_loss_prefers_profitable_tail_selection() -> None:
    returns = torch.tensor([[-0.03, -0.01, 0.0, 0.01, 0.03]])
    correct = torch.tensor([[-2.0, -1.0, 0.0, 1.0, 2.0]])
    reversed_scores = -correct

    correct_loss, correct_metrics = soft_portfolio_loss(
        correct,
        returns,
        temperature=0.1,
        one_way_cost_bps=0.0,
    )
    reversed_loss, _ = soft_portfolio_loss(
        reversed_scores,
        returns,
        temperature=0.1,
        one_way_cost_bps=0.0,
    )

    assert correct_loss < reversed_loss
    assert correct_metrics["soft_net_spread"] > 0.0


def test_checkpoint_score_rewards_spread_and_penalizes_turnover() -> None:
    cfg = AdvancedScorerConfig()
    base = {
        "rank_ic_mean": 0.03,
        "after_cost_top_bottom_spread_mean": 0.003,
        "top_bottom_positive_fraction": 0.52,
        "mean_one_way_turnover": 1.0,
    }
    better_spread = {**base, "after_cost_top_bottom_spread_mean": 0.006}
    higher_turnover = {**base, "mean_one_way_turnover": 1.5}

    assert checkpoint_selection_score(better_spread, cfg) > checkpoint_selection_score(
        base,
        cfg,
    )
    assert checkpoint_selection_score(higher_turnover, cfg) < checkpoint_selection_score(
        base,
        cfg,
    )
