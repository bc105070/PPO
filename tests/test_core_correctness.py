from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

PACKAGE_PARENT = Path(__file__).resolve().parents[2]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from fppo.baselines import _risk_parity_weights, _shrink_cov
from fppo.config import Config, validate_config
from fppo.env import VectorizedPortfolioEnv
from fppo.config import V_NOM
from fppo.models import AssetScorer, PatchTST
from fppo.portfolio import apply_selection_bias_to_action, compute_costs_from_weights, execute_weights_with_costs, knobs_to_weights, portfolio_weights_from_shares
from fppo.ppo import RolloutBuffer, build_xz, compute_selection_diagnostics, cross_sectional_rank_loss, ppo_update
from fppo.reward import compute_reward_terms
from fppo.split_dataset import temporal_split
from fppo.utils import gaussian_logprob


def _make_env_at_ptr(
    prices: np.ndarray,
    returns: np.ndarray,
    features: np.ndarray,
    cfg: Config,
    ptr: int,
) -> VectorizedPortfolioEnv:
    device = torch.device("cpu")
    volumes = np.ones_like(prices, dtype=np.float32) * 1_000_000.0
    env = VectorizedPortfolioEnv(prices, features, returns, volumes, cfg, device)
    env.ptrs = [ptr]
    env.step_counts = [0]
    env.w_prev = env.base_w.clone()
    env.q_prev = torch.zeros_like(env.q_prev)
    env.W_prev = torch.ones_like(env.W_prev)
    env.W_peak_prev = torch.ones_like(env.W_peak_prev)
    env.drawdown_prev = torch.zeros_like(env.drawdown_prev)
    env.cash_age_prev = torch.zeros_like(env.cash_age_prev)
    env.turn_prev = torch.zeros_like(env.turn_prev)
    env.cost_ante_prev = torch.zeros_like(env.cost_ante_prev)
    env.cost_post_prev = torch.zeros_like(env.cost_post_prev)
    env.state = env._gather_state(torch.zeros(1, 1))
    return env


def test_knobs_to_weights_respects_portfolio_constraints() -> None:
    torch.manual_seed(0)
    batch_size = 16
    n_assets = 5
    action = torch.randn(batch_size, 2 * n_assets + 2)
    s_max = 1.0
    s_min_frac = 0.2

    w_exec, cash, short_intensity, _tilde_w, long_dist, short_dist = knobs_to_weights(
        action,
        S_MAX=s_max,
        s_min_frac=s_min_frac,
    )

    assert w_exec.shape == (batch_size, n_assets + 1)
    assert torch.all((cash >= 0.0) & (cash <= 1.0))
    assert torch.all(short_intensity >= s_min_frac * s_max)
    assert torch.all(short_intensity <= s_max)
    assert torch.allclose(long_dist.sum(dim=-1), torch.ones(batch_size), atol=1e-6)
    assert torch.allclose(short_dist.sum(dim=-1), torch.ones(batch_size), atol=1e-6)
    assert torch.allclose(w_exec.sum(dim=-1), torch.ones(batch_size), atol=1e-6)

    risk_w = w_exec[:, 1:]
    realized_short = torch.relu(-risk_w).sum(dim=-1, keepdim=True)
    assert torch.all(realized_short <= (1.0 - cash) * short_intensity + 1e-6)


def test_selection_controls_are_noop_when_disabled() -> None:
    torch.manual_seed(0)
    action = torch.randn(4, 8)
    selection_scores = torch.randn(4, 3)

    base = knobs_to_weights(action, S_MAX=1.0, s_min_frac=0.0)
    disabled = knobs_to_weights(
        apply_selection_bias_to_action(action, selection_scores, selection_bias_scale=0.0),
        S_MAX=1.0,
        s_min_frac=0.0,
        selection_scores=selection_scores,
        selection_bias_scale=0.0,
        selection_topk=0,
    )

    for lhs, rhs in zip(base, disabled):
        assert torch.allclose(lhs, rhs, atol=1e-6)


def test_selection_topk_masks_long_side_but_keeps_portfolio_constraints() -> None:
    action = torch.zeros(1, 8)
    selection_scores = torch.tensor([[3.0, 1.0, -2.0]])

    w_exec, cash, short_intensity, _tilde_w, long_dist, _short_dist = knobs_to_weights(
        action,
        S_MAX=1.0,
        selection_scores=selection_scores,
        selection_topk=2,
    )

    assert torch.allclose(long_dist[:, 2], torch.zeros(1), atol=1e-8)
    assert torch.allclose(long_dist.sum(dim=-1), torch.ones(1), atol=1e-6)
    assert torch.allclose(w_exec.sum(dim=-1), torch.ones(1), atol=1e-6)
    assert torch.all((cash >= 0.0) & (cash <= 1.0))
    assert torch.all(short_intensity >= 0.0)


def test_cross_sectional_rank_loss_prefers_correct_order() -> None:
    future_return = torch.tensor([[-0.03, -0.01, 0.01, 0.03]])
    correct = future_return.clone()
    reversed_scores = -future_return

    assert cross_sectional_rank_loss(
        correct,
        future_return,
    ) < cross_sectional_rank_loss(reversed_scores, future_return)


def test_cross_sectional_rank_loss_has_finite_gradient_for_constant_scores() -> None:
    scores = torch.zeros(2, 4, requires_grad=True)
    future_return = torch.tensor(
        [[-0.03, -0.01, 0.01, 0.03], [0.02, -0.02, 0.01, -0.01]]
    )

    loss = cross_sectional_rank_loss(scores, future_return)
    loss.backward()

    assert torch.isfinite(loss)
    assert scores.grad is not None
    assert torch.isfinite(scores.grad).all()


def test_constant_selection_scores_have_zero_rank_ic() -> None:
    diagnostics = compute_selection_diagnostics(
        torch.zeros(2, 4),
        torch.tensor(
            [[-0.03, -0.01, 0.01, 0.03], [0.02, -0.02, 0.01, -0.01]]
        ),
        torch.zeros(2, 5),
        topk=2,
    )

    assert torch.allclose(
        diagnostics["selection_rank_ic"],
        torch.zeros(2, 1),
        atol=1e-7,
    )
    assert torch.allclose(
        diagnostics["topk_hit_rate"],
        torch.zeros(2, 1),
        atol=1e-7,
    )
    assert torch.allclose(
        diagnostics["top_bottom_spread"],
        torch.zeros(2, 1),
        atol=1e-7,
    )
    assert torch.allclose(
        diagnostics["selection_signal_active"],
        torch.zeros(2, 1),
        atol=1e-7,
    )


def test_rank_loss_is_invariant_to_permutations_with_tied_returns() -> None:
    prediction = torch.tensor([[0.1, 0.2, -0.3, 0.4]])
    future_return = torch.tensor([[0.01, 0.01, -0.02, 0.03]])
    permutation = torch.tensor([1, 0, 2, 3])

    original = cross_sectional_rank_loss(prediction, future_return)
    permuted = cross_sectional_rank_loss(
        prediction[:, permutation],
        future_return[:, permutation],
    )

    assert torch.allclose(original, permuted, atol=1e-7)


def test_reward_terms_charge_cost_once_and_report_turnover_conventions() -> None:
    cfg = Config(
        lambda_cash=0.0,
        lambda_dd=0.0,
        lambda_turnover=0.0,
    )
    terms = compute_reward_terms(
        W_prev=torch.ones(1, 1),
        W_peak_prev=torch.ones(1, 1),
        gross=torch.ones(1, 1),
        cost_total=torch.tensor([[0.01]]),
        w_exec=torch.tensor([[0.0, 1.0]]),
        w_prev=torch.tensor([[1.0, 0.0]]),
        cash_age_prev=torch.zeros(1, 1),
        cfg=cfg,
    )

    assert torch.allclose(terms.W_next_raw, torch.tensor([[0.99]]))
    assert torch.allclose(terms.reward_env, torch.log(torch.tensor([[0.99]])))
    assert torch.allclose(terms.turnover_l1, torch.tensor([[2.0]]))
    assert torch.allclose(terms.turnover_one_way, torch.tensor([[1.0]]))


def test_reward_terms_have_zero_drawdown_at_new_high_and_cap_cash_age() -> None:
    cfg = Config(
        cash_tau=0.25,
        cash_age_cap=3,
        lambda_cash=0.0,
        lambda_dd=1.0,
        lambda_turnover=0.0,
    )
    terms = compute_reward_terms(
        W_prev=torch.ones(1, 1),
        W_peak_prev=torch.ones(1, 1),
        gross=torch.tensor([[1.1]]),
        cost_total=torch.zeros(1, 1),
        w_exec=torch.tensor([[1.0, 0.0]]),
        w_prev=torch.tensor([[1.0, 0.0]]),
        cash_age_prev=torch.tensor([[10.0]]),
        cfg=cfg,
    )

    assert torch.equal(terms.drawdown, torch.zeros(1, 1))
    assert torch.equal(terms.cash_age, torch.tensor([[3.0]]))


def test_default_configuration_has_no_implicit_scorer() -> None:
    cfg = Config()

    assert cfg.selection_score_mode == "none"
    validate_config(cfg)


def test_attention_patch_pooling_starts_as_exact_mean_pooling() -> None:
    torch.manual_seed(11)
    mean_model = PatchTST(
        D_MODEL=8,
        PATCH_LEN=2,
        N_HEADS=2,
        N_LAYERS=1,
        pooling="mean",
    )
    attention_model = PatchTST(
        D_MODEL=8,
        PATCH_LEN=2,
        N_HEADS=2,
        N_LAYERS=1,
        pooling="attention",
    )
    example = torch.randn(3, 8, 5)
    _ = mean_model(example)
    _ = attention_model(example)
    attention_model.load_state_dict(mean_model.state_dict(), strict=False)

    mean_model.eval()
    attention_model.eval()
    with torch.no_grad():
        mean_output = mean_model(example)
        attention_output = attention_model(example)

    assert torch.allclose(attention_output, mean_output, atol=1e-7)
    assert attention_model.pool_query is not None
    assert torch.allclose(attention_model.pool_query, torch.zeros_like(attention_model.pool_query))


def test_config_validation_rejects_invalid_probability_and_model_shape() -> None:
    with np.testing.assert_raises_regex(ValueError, "gamma"):
        validate_config(Config(gamma=1.1))
    with np.testing.assert_raises_regex(ValueError, "d_model"):
        validate_config(Config(d_model=127, n_heads=4))


def test_risk_parity_produces_equal_positive_risk_contributions() -> None:
    rng = np.random.default_rng(7)
    observations = rng.normal(size=(120, 6))
    observations[:, 1] += 0.4 * observations[:, 0]
    observations[:, 2] -= 0.2 * observations[:, 0]

    weights = _risk_parity_weights(observations)
    covariance = _shrink_cov(observations, ridge=1e-5)
    contributions = weights * (covariance @ weights)

    assert np.isclose(weights.sum(), 1.0)
    assert np.all(weights > 0.0)
    assert np.all(contributions > 0.0)
    assert np.std(contributions) / np.mean(contributions) < 1e-6


def test_cost_function_has_zero_incremental_cost_when_target_shares_do_not_change() -> None:
    prices = torch.tensor([[10.0, 20.0]])
    w_exec = torch.tensor([[0.0, 0.5, 0.5]])
    q, _dq, _c_post, _c_ante, _c_impact, _c_tot = compute_costs_from_weights(
        w_exec,
        torch.zeros(1, 2),
        prices,
        impact_k=0.0,
    )

    _q2, dq2, c_post2, c_ante2, c_impact2, c_tot2 = compute_costs_from_weights(
        w_exec,
        q,
        prices,
        impact_k=0.0,
    )

    assert torch.allclose(dq2, torch.zeros_like(dq2))
    assert torch.allclose(c_post2, torch.zeros_like(c_post2))
    assert torch.allclose(c_ante2, torch.zeros_like(c_ante2))
    assert torch.allclose(c_impact2, torch.zeros_like(c_impact2))
    assert torch.allclose(c_tot2, torch.zeros_like(c_tot2))


def test_liquidity_cap_limits_executed_share_change_and_weights() -> None:
    prices = torch.tensor([[100.0]])
    adv = torch.tensor([[1_000.0]])
    w_target = torch.tensor([[0.0, 1.0]])

    result = execute_weights_with_costs(
        w_target,
        torch.zeros(1, 1),
        prices,
        adv=adv,
        impact_k=0.0,
        adv_participation_limit=0.1,
    )

    expected_dq = torch.tensor([[100.0]])
    expected_risk_weight = expected_dq * prices / V_NOM
    assert torch.allclose(result.dq, expected_dq)
    assert torch.allclose(result.q, expected_dq)
    assert torch.allclose(result.w_exec[:, 1:], expected_risk_weight)
    assert torch.allclose(result.w_exec[:, :1], 1.0 - expected_risk_weight)
    assert torch.allclose(result.liquidity_clip_fraction, torch.ones(1, 1))
    assert torch.allclose(result.liquidity_max_participation, torch.tensor([[0.1]]))


def test_execute_weights_scale_target_shares_with_current_wealth() -> None:
    prices = torch.tensor([[100.0]])
    wealth = torch.tensor([[2.0]])
    w_target = torch.tensor([[0.0, 1.0]])

    result = execute_weights_with_costs(
        w_target,
        torch.zeros(1, 1),
        prices,
        wealth=wealth,
        impact_k=0.0,
    )

    assert torch.allclose(result.q, torch.tensor([[2000.0]]))
    assert torch.allclose(result.w_exec[:, 1:], torch.tensor([[1.0]]))
    assert torch.allclose(result.w_exec[:, :1], torch.tensor([[0.0]]))


def test_portfolio_weights_from_shares_reflect_current_price_and_wealth() -> None:
    q_prev = torch.tensor([[1000.0]])
    prices = torch.tensor([[110.0]])
    wealth = torch.tensor([[1.2]])

    w_prev = portfolio_weights_from_shares(q_prev, prices, wealth)

    assert torch.allclose(w_prev[:, 1:], torch.tensor([[110000.0 / (V_NOM * 1.2)]]), atol=1e-6)
    assert torch.allclose(w_prev.sum(dim=-1), torch.ones(1), atol=1e-6)


def test_env_state_uses_past_window_and_step_uses_next_return_without_observation_leakage() -> None:
    cfg = Config(
        batch_envs=1,
        win_len=3,
        episode_length=10,
        lambda_cash=0.0,
        lambda_dd=0.0,
        lambda_turnover=0.0,
        impact_k=0.0,
    )
    prices = np.ones((10, 1), dtype=np.float32) * 100.0
    returns = (np.arange(10, dtype=np.float32) / 100.0).reshape(10, 1)
    features = np.arange(10, dtype=np.float32).reshape(10, 1, 1)

    env = _make_env_at_ptr(prices, returns, features, cfg, ptr=5)

    assert env.state.mkt_window.squeeze().tolist() == [2.0, 3.0, 4.0]
    assert env.state.prices.item() == 100.0
    assert env.state.r_next.item() == returns[6, 0]

    x, _z = build_xz(env.state)
    assert x.squeeze().tolist() == [2.0, 3.0, 4.0]

    w_exec = torch.tensor([[0.0, 1.0]])
    q_prev, *_ = compute_costs_from_weights(w_exec, torch.zeros(1, 1), env.state.prices, impact_k=0.0)
    env.q_prev = q_prev
    env.state.q_prev = q_prev

    _next_state, reward, info = env.step(w_exec)
    expected_gross = torch.tensor([[1.0 + returns[6, 0]]], dtype=info["gross"].dtype)

    assert torch.allclose(info["cost_total_rate"], torch.zeros_like(info["cost_total_rate"]))
    assert torch.allclose(info["gross"], expected_gross, atol=1e-6)
    assert torch.allclose(reward, torch.log(expected_gross), atol=1e-6)


def test_asset_scorer_and_selection_metrics_prefer_stronger_asset_without_lookahead_input() -> None:
    scorer = AssetScorer()
    x = torch.tensor(
        [
            [
                [0.5, 0.1, -0.2, 0.0],
                [0.1, -0.2, 0.0, 0.4],
            ]
        ],
        dtype=torch.float32,
    )
    x = x.reshape(1, 2, 4)
    z = torch.tensor([[0.6, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    scores = scorer(x, z)
    assert scores.shape == (1, 2)

    selection_scores = torch.tensor([[2.0, -1.0]])
    action = apply_selection_bias_to_action(torch.zeros(1, 6), selection_scores, selection_bias_scale=1.0)
    w_exec, _cash, _short_intensity, _tilde_w, long_dist, _short_dist = knobs_to_weights(action, S_MAX=1.0)
    metrics = compute_selection_diagnostics(
        selection_scores,
        r_next=torch.tensor([[0.03, -0.01]]),
        w_real=w_exec,
        topk=1,
    )

    assert long_dist[0, 0] > long_dist[0, 1]
    assert metrics["selection_ic"].item() > 0.0
    assert torch.allclose(metrics["topk_hit_rate"], torch.ones_like(metrics["topk_hit_rate"]))


def test_env_state_recomputes_current_weights_from_shares_and_wealth() -> None:
    cfg = Config(batch_envs=1, win_len=2, episode_length=10)
    prices = np.ones((8, 1), dtype=np.float32) * 100.0
    prices[4, 0] = 110.0
    returns = np.zeros((8, 1), dtype=np.float32)
    features = np.zeros((8, 1, 1), dtype=np.float32)
    env = _make_env_at_ptr(prices, returns, features, cfg, ptr=4)
    env.q_prev = torch.tensor([[1000.0]])
    env.W_prev = torch.tensor([[1.2]])
    env.state = env._gather_state(torch.zeros(1, 1))

    expected_risk_weight = torch.tensor([[110000.0 / (V_NOM * 1.2)]])
    assert torch.allclose(env.state.w_prev[:, 1:], expected_risk_weight, atol=1e-6)
    assert torch.allclose(env.state.w_prev.sum(dim=-1), torch.ones(1), atol=1e-6)


def test_gae_done_mask_blocks_bootstrap_across_terminal_transition() -> None:
    buf = RolloutBuffer()
    entries = [
        {"r": torch.tensor([[1.0]]), "v": torch.tensor([[10.0]]), "done": torch.tensor([[1.0]])},
        {"r": torch.tensor([[1.0]]), "v": torch.tensor([[10.0]]), "done": torch.tensor([[0.0]])},
    ]
    for entry in entries:
        buf.add(entry)

    buf.compute_gae(gamma=0.9, lam=0.8, v_boot=torch.tensor([[5.0]]))

    adv = buf.stacked("adv")
    assert torch.allclose(adv[1], torch.tensor([[-4.5]]), atol=1e-6)
    assert torch.allclose(adv[0], torch.tensor([[-9.0]]), atol=1e-6)


def test_ppo_probability_ratio_is_one_when_policy_logprob_is_unchanged() -> None:
    action = torch.tensor([[0.1, -0.2, 0.3]])
    mu = torch.tensor([[0.0, 0.0, 0.0]])
    sigma = torch.tensor([[0.5, 0.7, 1.0]])

    old_logp = gaussian_logprob(action, mu, sigma)
    new_logp = gaussian_logprob(action, mu, sigma)
    ratio = torch.exp(new_logp - old_logp)

    assert torch.allclose(ratio, torch.ones_like(ratio), atol=1e-7)


def test_zero_return_market_does_not_create_wealth_or_reward_without_costs() -> None:
    cfg = Config(
        batch_envs=1,
        win_len=2,
        episode_length=10,
        lambda_cash=0.0,
        lambda_dd=0.0,
        lambda_turnover=0.0,
        cost_scale=0.0,
        impact_k=0.0,
    )
    prices = np.ones((8, 1), dtype=np.float32) * 100.0
    returns = np.zeros((8, 1), dtype=np.float32)
    features = np.zeros((8, 1, 1), dtype=np.float32)
    env = _make_env_at_ptr(prices, returns, features, cfg, ptr=3)

    _next_state, reward, info = env.step(torch.tensor([[0.0, 1.0]]))

    assert torch.allclose(info["gross"], torch.ones_like(info["gross"]))
    assert torch.allclose(info["cost_total_rate"], torch.zeros_like(info["cost_total_rate"]))
    assert torch.allclose(reward, torch.zeros_like(reward))
    assert torch.allclose(env.W_prev, torch.ones_like(env.W_prev))


def test_single_rising_asset_rewards_risky_exposure_more_than_cash() -> None:
    cfg = Config(
        batch_envs=1,
        win_len=2,
        episode_length=10,
        lambda_cash=0.0,
        lambda_dd=0.0,
        lambda_turnover=0.0,
        cost_scale=0.0,
        impact_k=0.0,
    )
    prices = np.ones((8, 1), dtype=np.float32) * 100.0
    returns = np.zeros((8, 1), dtype=np.float32)
    returns[4, 0] = 0.02
    features = np.zeros((8, 1, 1), dtype=np.float32)

    cash_env = _make_env_at_ptr(prices, returns, features, cfg, ptr=3)
    _next_state, cash_reward, _info = cash_env.step(torch.tensor([[1.0, 0.0]]))

    risk_env = _make_env_at_ptr(prices, returns, features, cfg, ptr=3)
    _next_state, risk_reward, info = risk_env.step(torch.tensor([[0.0, 1.0]]))

    assert torch.allclose(info["gross"], torch.tensor([[1.02]]), atol=1e-6)
    assert torch.allclose(cash_reward, torch.zeros_like(cash_reward))
    assert risk_reward.item() > cash_reward.item()


def test_turnover_penalty_reduces_environment_reward() -> None:
    prices = np.ones((8, 1), dtype=np.float32) * 100.0
    returns = np.zeros((8, 1), dtype=np.float32)
    returns[4, 0] = 0.02
    features = np.zeros((8, 1, 1), dtype=np.float32)

    base_cfg = Config(
        batch_envs=1,
        win_len=2,
        episode_length=10,
        lambda_cash=0.0,
        lambda_dd=0.0,
        lambda_turnover=0.0,
        cost_scale=0.0,
        impact_k=0.0,
        adv_participation_limit=0.0,
    )
    penalized_cfg = Config(
        batch_envs=1,
        win_len=2,
        episode_length=10,
        lambda_cash=0.0,
        lambda_dd=0.0,
        lambda_turnover=0.01,
        cost_scale=0.0,
        impact_k=0.0,
        adv_participation_limit=0.0,
    )

    base_env = _make_env_at_ptr(prices, returns, features, base_cfg, ptr=3)
    _next_state, base_reward, _info = base_env.step(torch.tensor([[0.0, 1.0]]))

    penalized_env = _make_env_at_ptr(prices, returns, features, penalized_cfg, ptr=3)
    _next_state, penalized_reward, info = penalized_env.step(torch.tensor([[0.0, 1.0]]))

    assert torch.allclose(info["turnover"], torch.tensor([[2.0]]), atol=1e-6)
    assert torch.allclose(info["pen_turnover"], torch.tensor([[0.02]]), atol=1e-6)
    assert torch.allclose(base_reward - penalized_reward, info["pen_turnover"], atol=1e-6)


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
        sigma_a = torch.clamp(torch.exp(log_sigma_a), self.cfg.sigma_min, self.cfg.sigma_max)
        return mu_a, sigma_a, self.v(h)


class _TinyAssetScorer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(2, 1)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([x.mean(dim=1), z], dim=-1)
        return self.proj(feat)


def test_ppo_update_returns_standard_diagnostics() -> None:
    torch.manual_seed(0)
    cfg = Config(ppo_epochs=1, minibatch_size=2, clip_eps=0.2, target_kl=0.02, sigma_min=0.05, sigma_max=1.0)
    patchtst = _TinyPatch()
    asset_scorer = _TinyAssetScorer()
    policy = _TinyPolicy(cfg)
    opt = torch.optim.Adam(list(policy.parameters()) + list(patchtst.parameters()) + list(asset_scorer.parameters()), lr=1e-3)
    buf = RolloutBuffer()

    for reward in [0.1, -0.1]:
        x = torch.randn(2, 1, 1)
        z = torch.randn(2, 1)
        h = torch.cat([patchtst(x), z], dim=-1)
        with torch.no_grad():
            mu, sigma, v = policy(h)
            action = mu + 0.1 * sigma
            logp = gaussian_logprob(action, mu, sigma)
        buf.add({
            "x": x,
            "z": z,
            "a": action,
            "logp": logp,
            "v": v,
            "r": torch.full((2, 1), reward),
            "done": torch.zeros(2, 1),
        })

    buf.compute_gae(gamma=0.99, lam=0.95, v_boot=torch.zeros(2, 1))
    metrics = ppo_update(policy, patchtst, asset_scorer, opt, buf, cfg)

    for key in ["loss_pi", "loss_v", "policy_entropy", "approx_kl", "clip_fraction", "value_explained_var", "kl_early_stop_count"]:
        assert key in metrics
        assert np.isfinite(metrics[key])


def test_ppo_kl_guard_skips_the_update_that_exceeds_threshold() -> None:
    torch.manual_seed(0)
    cfg = Config(
        ppo_epochs=1,
        minibatch_size=2,
        target_kl=1e-6,
        selection_score_mode="none",
    )
    patchtst = _TinyPatch()
    asset_scorer = _TinyAssetScorer()
    policy = _TinyPolicy(cfg)
    opt = torch.optim.Adam(
        list(policy.parameters()) + list(patchtst.parameters()),
        lr=1e-3,
    )
    buf = RolloutBuffer()
    x = torch.randn(2, 1, 1)
    z = torch.randn(2, 1)
    h = torch.cat([patchtst(x), z], dim=-1)
    with torch.no_grad():
        mu, sigma, v = policy(h)
        action = mu
        current_logp = gaussian_logprob(action, mu, sigma)
    buf.add(
        {
            "x": x,
            "z": z,
            "a": action,
            "logp": current_logp - 2.0,
            "v": v,
            "r": torch.ones(2, 1),
            "done": torch.zeros(2, 1),
        }
    )
    buf.compute_gae(gamma=0.99, lam=0.95, v_boot=torch.zeros(2, 1))
    before = [parameter.detach().clone() for parameter in policy.parameters()]

    metrics = ppo_update(policy, patchtst, asset_scorer, opt, buf, cfg)

    after = list(policy.parameters())
    assert metrics["kl_early_stop_count"] == 1.0
    assert metrics["kl_stop_value"] > cfg.target_kl
    for old, new in zip(before, after):
        assert torch.equal(old, new)


def test_temporal_split_preserves_order_and_ratio() -> None:
    import pandas as pd

    df = pd.DataFrame({
        "timestamp": pd.date_range("2022-01-03", periods=40, freq="D").strftime("%Y-%m-%d"),
        "x": list(range(40)),
    })
    train_df, test_df = temporal_split(df, train_ratio=0.6)

    assert len(train_df) == 24
    assert len(test_df) == 16
    assert train_df["timestamp"].iloc[0] == "2022-01-03"
    assert train_df["timestamp"].iloc[-1] == "2022-01-26"
    assert test_df["timestamp"].iloc[0] == "2022-01-27"
    assert test_df["timestamp"].iloc[-1] == "2022-02-11"
    assert train_df["x"].iloc[0] == 0
    assert train_df["x"].iloc[-1] == 23
    assert test_df["x"].iloc[0] == 24
    assert test_df["x"].iloc[-1] == 39
