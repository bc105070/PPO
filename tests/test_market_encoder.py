from __future__ import annotations

import sys
from pathlib import Path

import torch

PACKAGE_PARENT = Path(__file__).resolve().parents[2]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from fppo.config import Config
from fppo.models import MarketAuxHeads, PatchTST
from fppo.ppo import (
    MARKET_STATE_STATS_DIM,
    RolloutBuffer,
    build_h_from_xz,
    build_market_aux_targets,
    build_market_state_summary,
    fit_market_state_stats,
    fit_market_aux_target_stats,
    normalize_market_state_summary,
    ppo_update,
)
from fppo.utils import gaussian_logprob


def test_market_aux_targets_mask_future_data_and_episode_boundaries() -> None:
    returns = torch.arange(30, dtype=torch.float32).reshape(10, 3) / 100.0
    targets, mask = build_market_aux_targets(
        returns,
        ptrs=[1, 7, 7],
        step_counts=[0, 0, 8],
        episode_length=10,
        return_horizon=2,
        vol_horizon=3,
        corr_horizon=3,
    )

    assert targets.shape == (3, 3)
    assert torch.all(mask[0] == 1.0)
    assert torch.equal(mask[1], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.all(mask[2] == 0.0)


def test_market_aux_target_statistics_are_finite() -> None:
    returns = torch.randn(20, 4) * 0.01
    mean, std = fit_market_aux_target_stats(returns, 2, 4, 4)

    assert mean.shape == (3,)
    assert std.shape == (3,)
    assert torch.isfinite(mean).all()
    assert torch.isfinite(std).all()
    assert torch.all(std > 0.0)


def test_per_window_normalization_ignores_feature_level_shift() -> None:
    torch.manual_seed(7)
    model = PatchTST(
        D_MODEL=8,
        PATCH_LEN=2,
        N_HEADS=2,
        N_LAYERS=1,
        market_window_norm="per_window",
    )
    model.eval()
    x = torch.randn(2, 8, 5)
    shifted = x + torch.tensor([3.0, -2.0, 0.5, 1.0, -4.0])

    with torch.no_grad():
        output = model(x)
        shifted_output = model(shifted)

    assert torch.allclose(output, shifted_output, atol=1e-5, rtol=1e-5)


def test_market_state_summary_uses_only_historical_return_channel() -> None:
    # Two assets, three raw features each. Only channel zero is a return.
    returns = torch.tensor(
        [[[0.01, 0.01], [0.02, 0.02], [-0.01, -0.01], [0.03, 0.03]]]
    )
    x = torch.zeros(1, 4, 6)
    x.view(1, 4, 2, 3)[..., 0] = returns
    z = torch.zeros(1, 3 * 2 + 5)

    reference = build_market_state_summary(x, z, recent_window=2)
    changed_non_return_features = x.clone()
    changed_non_return_features.view(1, 4, 2, 3)[..., 1:] = 10_000.0
    changed = build_market_state_summary(
        changed_non_return_features,
        z,
        recent_window=2,
    )

    assert reference.shape == (1, MARKET_STATE_STATS_DIM)
    assert torch.allclose(reference, changed, atol=1e-7)
    # The latest two equal-weight market returns are -1% and +3%.
    assert torch.allclose(reference[:, 0], torch.tensor([0.01]), atol=1e-7)
    assert torch.allclose(reference[:, 3], torch.ones(1), atol=1e-7)


def test_market_state_training_normalizer_is_finite_and_m2_1_extends_state() -> None:
    torch.manual_seed(11)
    features = torch.randn(16, 3, 4) * 0.02
    mean, std = fit_market_state_stats(features, win_len=4, recent_window=2)

    assert mean.shape == (MARKET_STATE_STATS_DIM,)
    assert std.shape == (MARKET_STATE_STATS_DIM,)
    assert torch.isfinite(mean).all()
    assert torch.isfinite(std).all()
    assert torch.all(std > 0.0)

    cfg = Config(
        d_model=8,
        patch_len=2,
        n_heads=2,
        n_layers=1,
        market_state_stats_enabled=True,
        market_state_recent_window=2,
    )
    model = PatchTST(D_MODEL=8, PATCH_LEN=2, N_HEADS=2, N_LAYERS=1)
    x = torch.randn(2, 4, 12)
    z = torch.zeros(2, 3 * 3 + 5)
    h = build_h_from_xz(x, z, model, cfg, (mean, std))
    raw_summary = build_market_state_summary(x, z, recent_window=2)
    normalized = normalize_market_state_summary(raw_summary, (mean, std))

    assert h.shape == (2, 8 + MARKET_STATE_STATS_DIM + z.shape[-1])
    assert normalized.shape == (2, MARKET_STATE_STATS_DIM)
    assert torch.isfinite(h).all()


class _TinyPatch(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.mean(dim=1))


class _TinyPolicy(torch.nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.pi = torch.nn.Linear(2, 2)
        self.v = torch.nn.Linear(2, 1)

    def forward(self, h: torch.Tensor):
        out = self.pi(h)
        mu_a, log_sigma_a = out.chunk(2, dim=-1)
        sigma_a = torch.clamp(
            torch.exp(log_sigma_a),
            self.cfg.sigma_min,
            self.cfg.sigma_max,
        )
        return mu_a, sigma_a, self.v(h)


class _TinyAssetScorer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(2, 1)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([x.mean(dim=1), z], dim=-1))


def test_auxiliary_update_keeps_external_scorer_unchanged() -> None:
    torch.manual_seed(3)
    cfg = Config(
        selection_score_mode="external",
        ppo_epochs=1,
        minibatch_size=2,
        target_kl=0.0,
    )
    patchtst = _TinyPatch()
    policy = _TinyPolicy(cfg)
    scorer = _TinyAssetScorer()
    aux_heads = MarketAuxHeads(d_model=1, hidden_dim=4)
    optimizer = torch.optim.Adam(
        list(policy.parameters())
        + list(patchtst.parameters())
        + list(aux_heads.parameters()),
        lr=1e-3,
    )
    buffer = RolloutBuffer()

    for _ in range(2):
        x = torch.randn(2, 1, 1)
        z = torch.randn(2, 1)
        h = torch.cat([patchtst(x), z], dim=-1)
        with torch.no_grad():
            mu, sigma, value = policy(h)
            action = mu + 0.1 * sigma
            logp = gaussian_logprob(action, mu, sigma)
        buffer.add(
            {
                "x": x,
                "z": z,
                "a": action,
                "logp": logp,
                "v": value,
                "r": torch.ones(2, 1),
                "done": torch.zeros(2, 1),
                "selection_scores": torch.zeros(2, 1),
                "market_aux_target": torch.randn(2, 3),
                "market_aux_mask": torch.ones(2, 3),
            }
        )

    buffer.compute_gae(0.99, 0.95, torch.zeros(2, 1))
    scorer_before = [parameter.detach().clone() for parameter in scorer.parameters()]
    ppo_update(
        policy,
        patchtst,
        scorer,
        optimizer,
        buffer,
        cfg,
        market_aux_heads=aux_heads,
    )

    for before, after in zip(scorer_before, scorer.parameters()):
        assert torch.equal(before, after)
