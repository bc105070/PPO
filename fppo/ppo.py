from __future__ import annotations

"""PPO rollout collection, state construction, diagnostics, and policy updates.

This module bridges the causal environment and neural models. Future returns
appear only in rewards or training-only auxiliary targets, never in the state
representation passed to the actor at decision time.
"""

from typing import Dict, List, Tuple

import torch

from .config import Config, EPS
from .env import EnvState, VectorizedPortfolioEnv
from .models import ActorCritic, AssetScorer, MarketAuxHeads, PatchTST
from .portfolio import apply_selection_bias_to_action, execute_weights_with_costs, knobs_to_weights
from .reward import compute_reward_terms
from .utils import featurize_all_assets, gaussian_entropy, gaussian_logprob


# These are raw market-regime summaries taken from the historical state window.
# They complement M2's normalized PatchTST input without supplying future data.
MARKET_STATE_STAT_NAMES = (
    "recent_trend",
    "recent_volatility",
    "window_volatility",
    "breadth",
    "cross_section_dispersion",
    "mean_pairwise_correlation",
)
MARKET_STATE_STATS_DIM = len(MARKET_STATE_STAT_NAMES)
MarketStateStats = Tuple[torch.Tensor, torch.Tensor]


class RolloutBuffer:
    """Store one on-policy trajectory and expose flattened PPO minibatches."""
    def __init__(self):
        self.data: Dict[str, List[torch.Tensor]] = {}

    def add(self, entry: Dict[str, torch.Tensor]) -> None:
        for k, v in entry.items():
            self.data.setdefault(k, []).append(v)

    def stacked(self, key: str) -> torch.Tensor:
        return torch.stack(self.data[key], dim=0)

    def compute_gae(self, gamma: float, lam: float, v_boot: torch.Tensor) -> None:
        """Compute generalized advantages backwards, resetting across done flags."""
        rewards = self.stacked("r")  # [T, B, 1]
        values = self.stacked("v")
        dones = self.stacked("done")
        T, B, _ = rewards.shape

        adv = torch.zeros_like(rewards)
        gae = torch.zeros(B, 1, device=rewards.device)
        v_next = v_boot
        for t in reversed(range(T)):
            delta = rewards[t] + gamma * v_next * (1.0 - dones[t]) - values[t]
            gae = delta + gamma * lam * (1.0 - dones[t]) * gae
            adv[t] = gae
            v_next = values[t]
        ret = adv + values
        self.data["adv"] = [a.detach() for a in adv]
        self.data["ret"] = [r.detach() for r in ret]

    def iter_minibatches(self, batch_size: int):
        flat = {}
        T = len(self.data["r"])
        B = self.data["r"][0].shape[0]
        for k, lst in self.data.items():
            x = torch.stack(lst, dim=0)
            flat[k] = x.reshape(T * B, *x.shape[2:])
        idx = torch.randperm(T * B)
        for start in range(0, T * B, batch_size):
            mb_idx = idx[start:start + batch_size]
            yield {k: v[mb_idx] for k, v in flat.items()}

    def mean(self, key: str) -> torch.Tensor:
        return self.stacked(key).mean()

    def median(self, key: str) -> torch.Tensor:
        x = self.stacked(key)
        return x.median()



def build_xz(state: EnvState) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split an environment state into market history ``x`` and account state ``z``."""
    # x: [B, L, F_flat]
    x = featurize_all_assets(state.mkt_window)
    # z: [B, internal_dim]
    # z contains current holdings/accounting summaries, never future returns.
    z = torch.cat([
        state.w_prev[:, 1:],
        state.w_prev[:, :1],
        torch.log(state.W_prev + EPS),
        state.drawdown_prev,
        state.cash_age_prev,
        state.turn_prev,
        state.cost_ante_prev,
        state.cost_post_prev,
    ], dim=-1)
    return x, z


def build_market_state_summary(
    x: torch.Tensor,
    z: torch.Tensor,
    recent_window: int,
) -> torch.Tensor:
    """Summarize the raw-return market regime from an already historical window.

    `x` contains exactly the observations available to the policy. Feature zero
    is the one-period asset return, so the summary intentionally does not use
    `r_next`, future target labels, prices after the decision point, or scorer
    outputs.
    """
    if x.ndim != 3 or z.ndim != 2:
        raise ValueError("Expected x=[batch,time,features] and z=[batch,features].")
    n_assets = (z.shape[-1] - 5) // 3
    if n_assets <= 0 or (z.shape[-1] - 5) % 3 != 0:
        raise ValueError(f"Could not infer asset count from z={tuple(z.shape)}.")
    if x.shape[-1] % n_assets != 0:
        raise ValueError(f"Could not reshape x={tuple(x.shape)} into {n_assets} assets.")
    if recent_window <= 0:
        raise ValueError("recent_window must be positive.")

    batch_size, window_len, flat_dim = x.shape
    per_asset_features = flat_dim // n_assets
    asset_returns = x.reshape(batch_size, window_len, n_assets, per_asset_features)[..., 0]
    recent_len = min(int(recent_window), window_len)
    recent_asset_returns = asset_returns[:, -recent_len:]
    market_returns = asset_returns.mean(dim=-1)
    recent_market_returns = market_returns[:, -recent_len:]

    recent_trend = recent_market_returns.mean(dim=-1)
    recent_volatility = recent_market_returns.std(dim=-1, unbiased=False)
    window_volatility = market_returns.std(dim=-1, unbiased=False)
    latest_returns = asset_returns[:, -1]
    breadth = (latest_returns > 0.0).to(x.dtype).mean(dim=-1)
    cross_section_dispersion = latest_returns.std(dim=-1, unbiased=False)

    # Mean pairwise correlation can be computed from standardized returns and
    # their cross-sectional sum, avoiding an expensive B x N x N matrix.
    if n_assets <= 1 or window_len <= 1:
        mean_pairwise_correlation = x.new_zeros(batch_size)
    else:
        centered = asset_returns - asset_returns.mean(dim=1, keepdim=True)
        asset_scale = torch.sqrt(centered.square().mean(dim=1)).clamp_min(1e-6)
        standardized = centered / asset_scale.unsqueeze(1)
        standardized_sum = standardized.sum(dim=-1)
        mean_pairwise_correlation = (
            standardized_sum.square().mean(dim=-1) - float(n_assets)
        ) / float(n_assets * (n_assets - 1))
        mean_pairwise_correlation = mean_pairwise_correlation.clamp(-1.0, 1.0)

    return torch.stack(
        (
            recent_trend,
            recent_volatility,
            window_volatility,
            breadth,
            cross_section_dispersion,
            mean_pairwise_correlation,
        ),
        dim=-1,
    )


def fit_market_state_stats(
    features: torch.Tensor,
    win_len: int,
    recent_window: int,
) -> MarketStateStats:
    """Fit M2.1 state-summary normalization on training windows only."""
    if features.ndim != 3:
        raise ValueError("features must have shape [time, assets, features].")
    if win_len <= 0 or recent_window <= 0:
        raise ValueError("win_len and recent_window must be positive.")
    if recent_window > win_len:
        raise ValueError("recent_window must not exceed win_len.")
    if features.shape[0] <= win_len:
        raise ValueError("Need more training rows than win_len to fit market-state statistics.")

    # `unfold` produces historical windows ending at each valid decision time.
    windows = features.unfold(0, win_len, 1)[:-1].permute(0, 3, 1, 2)
    n_assets = features.shape[1]
    dummy_z = features.new_zeros((windows.shape[0], 3 * n_assets + 5))
    summaries = []
    for start in range(0, windows.shape[0], 256):
        window_batch = windows[start:start + 256].reshape(
            -1, win_len, features.shape[1] * features.shape[2]
        )
        summaries.append(
            build_market_state_summary(
                window_batch,
                dummy_z[start:start + 256],
                recent_window,
            )
        )
    summary = torch.cat(summaries, dim=0)
    return summary.mean(dim=0), summary.std(dim=0, unbiased=False).clamp_min(1e-6)


def normalize_market_state_summary(
    summary: torch.Tensor,
    stats: MarketStateStats,
) -> torch.Tensor:
    mean, std = stats
    if mean.shape != (MARKET_STATE_STATS_DIM,) or std.shape != (MARKET_STATE_STATS_DIM,):
        raise ValueError("Market-state normalizer must contain one mean/std per summary feature.")
    return (summary - mean) / std.clamp_min(1e-6)


def build_h_from_xz(
    x: torch.Tensor,
    z: torch.Tensor,
    patchtst: PatchTST,
    cfg: Config | None = None,
    market_state_stats: MarketStateStats | None = None,
    market_state_summary: torch.Tensor | None = None,
) -> torch.Tensor:
    # Learned embedding consumes historical x only; optional regime summaries
    # are normalized with statistics fitted on training windows.
    e = patchtst(x)
    if cfg is not None and cfg.market_state_stats_enabled:
        if market_state_stats is None:
            raise ValueError("M2.1 requires training-fitted market-state normalization statistics.")
        raw_summary = market_state_summary
        if raw_summary is None:
            raw_summary = build_market_state_summary(
                x, z, cfg.market_state_recent_window
            )
        summary = normalize_market_state_summary(raw_summary, market_state_stats)
        return torch.cat([e, summary, z], dim=-1)
    return torch.cat([e, z], dim=-1)


def build_market_aux_targets(
    returns: torch.Tensor,
    ptrs: List[int],
    step_counts: List[int],
    episode_length: int,
    return_horizon: int,
    vol_horizon: int,
    corr_horizon: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build training-only future market targets for the current decision times.

    The returned targets are never part of EnvState or policy inputs. A column
    is masked when its future horizon crosses the data or episode boundary.
    """
    if returns.ndim != 2:
        raise ValueError("returns must have shape [time, assets].")
    horizons = (return_horizon, vol_horizon, corr_horizon)
    if any(h <= 0 for h in horizons):
        raise ValueError("Auxiliary horizons must be positive.")
    if len(ptrs) != len(step_counts):
        raise ValueError("ptrs and step_counts must have the same length.")

    # These targets supervise representation learning after the decision. The
    # mask prevents horizons that spill past an episode/data boundary.
    target = returns.new_zeros((len(ptrs), 3))
    mask = returns.new_zeros((len(ptrs), 3))
    market_returns = returns.mean(dim=-1)
    total_steps = returns.shape[0]
    for row, (ptr, step_count) in enumerate(zip(ptrs, step_counts)):
        for col, horizon in enumerate(horizons):
            start = ptr + 1
            end = start + horizon
            crosses_data = end > total_steps
            crosses_episode = step_count + horizon >= episode_length
            if crosses_data or crosses_episode:
                continue
            window = market_returns[start:end]
            if col == 0:
                target[row, col] = torch.prod(1.0 + window) - 1.0
            elif col == 1:
                target[row, col] = torch.log(torch.clamp(window.std(unbiased=False), min=1e-6))
            else:
                asset_window = returns[start:end]
                if asset_window.shape[0] < 2:
                    continue
                centered = asset_window - asset_window.mean(dim=0, keepdim=True)
                cov = centered.T @ centered / max(asset_window.shape[0] - 1, 1)
                scale = torch.sqrt(torch.diag(cov).clamp_min(1e-8))
                corr = cov / (scale[:, None] * scale[None, :] + 1e-8)
                n_assets = corr.shape[0]
                upper = corr[torch.triu_indices(n_assets, n_assets, offset=1).unbind()]
                if upper.numel() == 0:
                    continue
                mean_corr = upper.mean().clamp(-0.999, 0.999)
                target[row, col] = 0.5 * torch.log((1.0 + mean_corr) / (1.0 - mean_corr))
            mask[row, col] = 1.0
    return target, mask


def fit_market_aux_target_stats(
    returns: torch.Tensor,
    return_horizon: int,
    vol_horizon: int,
    corr_horizon: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fit auxiliary-target normalization statistics on the training data."""
    ptrs = list(range(returns.shape[0]))
    step_counts = [0] * len(ptrs)
    raw, mask = build_market_aux_targets(
        returns,
        ptrs,
        step_counts,
        returns.shape[0] + 1,
        return_horizon,
        vol_horizon,
        corr_horizon,
    )
    count = mask.sum(dim=0).clamp_min(1.0)
    mean = (raw * mask).sum(dim=0) / count
    variance = (((raw - mean) * mask).square()).sum(dim=0) / count
    std = torch.sqrt(variance).clamp_min(1e-6)
    return mean, std


def build_ht(state: EnvState, patchtst: PatchTST) -> torch.Tensor:
    x, z = build_xz(state)
    return build_h_from_xz(x, z, patchtst)


def resolve_selection_scores(
    state: EnvState,
    x: torch.Tensor,
    z: torch.Tensor,
    asset_scorer: AssetScorer,
    cfg: Config,
) -> torch.Tensor:
    if cfg.selection_score_mode == "learned":
        return asset_scorer(x, z)
    if cfg.selection_score_mode == "hybrid":
        residual = torch.tanh(asset_scorer(x, z))
        return state.selection_scores + cfg.scorer_residual_scale * residual
    if cfg.selection_score_mode in {"none", "external"}:
        return state.selection_scores
    raise ValueError(f"Unsupported selection_score_mode: {cfg.selection_score_mode}")


def cross_sectional_rank_loss(
    prediction: torch.Tensor,
    future_return: torch.Tensor,
) -> torch.Tensor:
    """Correlation loss between differentiable scores and tied target ranks."""
    target_rank = _average_cross_sectional_rank(future_return).to(
        dtype=prediction.dtype
    )
    target_rank = target_rank / max(future_return.shape[-1] - 1, 1)
    target_rank = 2.0 * target_rank - 1.0
    prediction_centered = prediction - prediction.mean(dim=-1, keepdim=True)
    target_centered = target_rank - target_rank.mean(dim=-1, keepdim=True)
    numerator = torch.sum(prediction_centered * target_centered, dim=-1)
    prediction_norm = torch.sqrt(
        torch.sum(prediction_centered.square(), dim=-1) + EPS
    )
    target_norm = torch.sqrt(
        torch.sum(target_centered.square(), dim=-1) + EPS
    )
    denominator = prediction_norm * target_norm
    return -(numerator / denominator).mean()


def _average_cross_sectional_rank(values: torch.Tensor) -> torch.Tensor:
    """Average ranks with exact tie handling; ranks start at zero."""
    lhs = values.unsqueeze(-1)
    rhs = values.unsqueeze(-2)
    less_count = (rhs < lhs).to(values.dtype).sum(dim=-1)
    equal_count = (rhs == lhs).to(values.dtype).sum(dim=-1)
    return less_count + 0.5 * (equal_count - 1.0)


def compute_selection_diagnostics(
    selection_scores: torch.Tensor,
    r_next: torch.Tensor,
    w_real: torch.Tensor,
    topk: int = 5,
    active_threshold: float = 0.01,
) -> Dict[str, torch.Tensor]:
    centered_scores = selection_scores - selection_scores.mean(dim=-1, keepdim=True)
    centered_returns = r_next - r_next.mean(dim=-1, keepdim=True)
    cov = torch.mean(centered_scores * centered_returns, dim=-1, keepdim=True)
    score_variance = torch.mean(
        centered_scores * centered_scores,
        dim=-1,
        keepdim=True,
    )
    score_std = torch.sqrt(score_variance + EPS)
    return_std = torch.sqrt(torch.mean(centered_returns * centered_returns, dim=-1, keepdim=True) + EPS)
    score_is_informative = score_variance > 1e-12
    selection_ic = torch.where(
        score_is_informative,
        cov / (score_std * return_std + EPS),
        torch.zeros_like(cov),
    )

    k = max(1, min(int(topk), selection_scores.shape[-1]))
    top_idx = torch.topk(selection_scores, k=k, dim=-1).indices
    bottom_idx = torch.topk(
        selection_scores,
        k=k,
        dim=-1,
        largest=False,
    ).indices
    top_returns = torch.gather(r_next, 1, top_idx)
    bottom_returns = torch.gather(r_next, 1, bottom_idx)
    topk_hit_rate = (top_returns > 0.0).float().mean(dim=-1, keepdim=True)
    top_bottom_spread = (
        top_returns.mean(dim=-1, keepdim=True)
        - bottom_returns.mean(dim=-1, keepdim=True)
    )
    topk_hit_rate = torch.where(
        score_is_informative,
        topk_hit_rate,
        torch.zeros_like(topk_hit_rate),
    )
    top_bottom_spread = torch.where(
        score_is_informative,
        top_bottom_spread,
        torch.zeros_like(top_bottom_spread),
    )

    score_rank = _average_cross_sectional_rank(selection_scores)
    return_rank = _average_cross_sectional_rank(r_next)
    score_rank = score_rank - score_rank.mean(dim=-1, keepdim=True)
    return_rank = return_rank - return_rank.mean(dim=-1, keepdim=True)
    rank_cov = torch.mean(score_rank * return_rank, dim=-1, keepdim=True)
    rank_score_std = torch.sqrt(
        torch.mean(score_rank.square(), dim=-1, keepdim=True) + EPS
    )
    rank_return_std = torch.sqrt(
        torch.mean(return_rank.square(), dim=-1, keepdim=True) + EPS
    )
    selection_rank_ic = torch.where(
        score_is_informative,
        rank_cov / (rank_score_std * rank_return_std + EPS),
        torch.zeros_like(rank_cov),
    )

    risk_weights = w_real[:, 1:]
    active_assets = (torch.abs(risk_weights) > float(active_threshold)).float().sum(dim=-1, keepdim=True)
    long_score_dispersion = selection_scores.std(dim=-1, keepdim=True, unbiased=False)

    return {
        "selection_ic": selection_ic,
        "selection_rank_ic": selection_rank_ic,
        "topk_hit_rate": topk_hit_rate,
        "top_bottom_spread": top_bottom_spread,
        "active_assets": active_assets,
        "long_score_dispersion": long_score_dispersion,
        "selection_signal_active": score_is_informative.to(selection_scores.dtype),
    }


def _counterfactual_reward_terms(
    state: EnvState,
    w_real: torch.Tensor,
    execution,
    cfg: Config,
) -> Dict[str, torch.Tensor]:
    w_risk = w_real[:, 1:]
    gross_return = torch.sum(w_risk * state.r_next, dim=-1, keepdim=True)
    gross = 1.0 + gross_return

    c_impact = cfg.cost_scale * execution.c_impact
    c_tot = cfg.cost_scale * execution.c_tot
    terms = compute_reward_terms(
        W_prev=state.W_prev,
        W_peak_prev=state.W_peak_prev,
        gross=gross,
        cost_total=c_tot,
        w_exec=w_real,
        w_prev=state.w_prev,
        cash_age_prev=state.cash_age_prev,
        cfg=cfg,
    )

    abs_risk = torch.abs(w_risk)
    risk_abs_exposure = torch.sum(abs_risk, dim=-1, keepdim=True)
    long_exposure = torch.relu(w_risk).sum(dim=-1, keepdim=True)
    short_exposure = torch.relu(-w_risk).sum(dim=-1, keepdim=True)
    max_abs_weight = torch.max(abs_risk, dim=-1, keepdim=True).values
    concentration = torch.sum(abs_risk * abs_risk, dim=-1, keepdim=True) / torch.clamp(risk_abs_exposure * risk_abs_exposure, min=EPS)

    return {
        "reward_env": terms.reward_env,
        "log_term": terms.log_term,
        "log_gross": terms.log_gross,
        "gross_return": gross_return,
        "cost_total_rate": c_tot,
        "c_impact": c_impact,
        "pen_cash": terms.pen_cash,
        "pen_dd": terms.pen_dd,
        "pen_turnover": terms.pen_turnover,
        "turnover": terms.turnover_l1,
        "turnover_one_way": terms.turnover_one_way,
        "drawdown": terms.drawdown,
        "cash": w_real[:, :1],
        "risk_abs_exposure": risk_abs_exposure,
        "long_exposure": long_exposure,
        "short_exposure": short_exposure,
        "net_risk_exposure": torch.sum(w_risk, dim=-1, keepdim=True),
        "max_abs_weight": max_abs_weight,
        "weight_concentration": concentration,
    }


@torch.no_grad()
def collect_rollout(
    env: VectorizedPortfolioEnv,
    policy: ActorCritic,
    patchtst: PatchTST,
    asset_scorer: AssetScorer,
    cfg: Config,
    lam_short: float = 0.0,
    track_weights: bool = False,
    market_aux_stats: Tuple[torch.Tensor, torch.Tensor] | None = None,
    market_state_stats: MarketStateStats | None = None,
):
    """Sample actions, step the environment, and record one on-policy rollout."""
    buffer = RolloutBuffer()
    weights_log = []
    state = env.state

    S_MAX = (cfg.l_max - 1.0) / 2.0

    for _ in range(cfg.rollout_len):
        aux_target, aux_mask = build_market_aux_targets(
            env.returns,
            env.ptrs,
            env.step_counts,
            env.episode_length,
            cfg.market_aux_return_horizon,
            cfg.market_aux_vol_horizon,
            cfg.market_aux_corr_horizon,
        )
        if market_aux_stats is not None:
            target_mean, target_std = market_aux_stats
            aux_target = (aux_target - target_mean) / target_std
        x, z = build_xz(state)
        raw_market_state_summary = (
            build_market_state_summary(x, z, cfg.market_state_recent_window)
            if cfg.market_state_stats_enabled
            else None
        )
        h = build_h_from_xz(
            x,
            z,
            patchtst,
            cfg,
            market_state_stats,
            raw_market_state_summary,
        )
        selection_scores = resolve_selection_scores(state, x, z, asset_scorer, cfg)

        mu_a, sigma_a, v = policy(h)
        mu_a_eff = apply_selection_bias_to_action(
            mu_a,
            selection_scores=selection_scores,
            selection_bias_scale=cfg.selection_bias_scale,
        )
        a, logp, ent = policy.sample(mu_a_eff, sigma_a)
        w_exec_mu, _c_mu_target, s_mu, _tilde_w_mu, _p_mu, _n_mu = knobs_to_weights(
            mu_a_eff,
            S_MAX=S_MAX,
            s_min_frac=cfg.s_min_frac,
            selection_scores=selection_scores,
            selection_topk=cfg.selection_topk,
        )

        w_exec, c, s, tilde_w, p, n = knobs_to_weights(
            a,
            S_MAX=S_MAX,
            s_min_frac=cfg.s_min_frac,
            selection_scores=selection_scores,
            selection_topk=cfg.selection_topk,
        )
        next_state, r_env, info = env.step(w_exec)
        w_real = info["w_exec"]
        execution_mu = execute_weights_with_costs(
            w_exec_mu,
            state.q_prev,
            state.prices,
            state.W_prev,
            state.adv,
            cfg.impact_k,
            cfg.impact_alpha,
            cfg.adv_participation_limit,
        )
        w_real_mu = execution_mu.w_exec
        terms_mu = _counterfactual_reward_terms(state, w_real_mu, execution_mu, cfg)
        selection_diag = compute_selection_diagnostics(selection_scores, state.r_next, w_real)

        # Shorting is available to the policy, but the target constraint is optional.
        # With the default short_target_frac=0, this records diagnostics without forcing short exposure.
        w_risk = w_real[:, 1:]
        S_real = torch.relu(-w_risk).sum(dim=-1, keepdim=True)
        w_risk_mu = w_real_mu[:, 1:]
        S_real_mu = torch.relu(-w_risk_mu).sum(dim=-1, keepdim=True)
        S_target = cfg.short_target_frac * (1.0 - c)
        g_short = S_target - S_real  # should be <= 0
        pen_short = float(lam_short) * torch.relu(g_short)

        # lightweight separation regularizer: discourage overlap between p and n
        overlap = torch.sum(p * n, dim=-1, keepdim=True)
        pen_sep = cfg.sep_coef * overlap

        r = r_env - pen_short - pen_sep
        turnover_sample = info["turnover"]
        turnover_mu = torch.sum(torch.abs(w_real_mu - state.w_prev), dim=-1, keepdim=True)
        cash_sample = w_real[:, :1]
        cash_mu = w_real_mu[:, :1]
        sample_abs_risk = torch.abs(w_risk)
        risk_abs_exposure = torch.sum(sample_abs_risk, dim=-1, keepdim=True)
        long_exposure = torch.relu(w_risk).sum(dim=-1, keepdim=True)
        max_abs_weight = torch.max(sample_abs_risk, dim=-1, keepdim=True).values
        weight_concentration = torch.sum(sample_abs_risk * sample_abs_risk, dim=-1, keepdim=True) / torch.clamp(risk_abs_exposure * risk_abs_exposure, min=EPS)
        gross_return = info["gross"] - 1.0

        if track_weights:
            weights_log.append(w_real.mean(dim=0).detach().cpu().numpy())

        entry = {
            "x": x.detach(),
            "z": z.detach(),
            "base_selection_scores": state.selection_scores.detach(),
            "selection_scores": selection_scores.detach(),
            "r_next": state.r_next.detach(),
            "a": a.detach(),
            "logp": logp.detach(),
            "v": v.detach(),
            "r": r.detach(),
            "r_env": r_env.detach(),
            "r_env_mu": terms_mu["reward_env"].detach(),
            "pen_short": pen_short.detach(),
            "pen_sep": pen_sep.detach(),
            "S_real": S_real.detach(),
            "S_real_mu": S_real_mu.detach(),
            "S_target": S_target.detach(),
            "g_short": g_short.detach(),
            "overlap": overlap.detach(),
            "s": s.detach(),
            "s_mu": s_mu.detach(),
            "c": c.detach(),
            "cash_sample": cash_sample.detach(),
            "cash_mu": cash_mu.detach(),
            "turnover_mu": turnover_mu.detach(),
            "gross_return": gross_return.detach(),
            "gross_return_mu": terms_mu["gross_return"].detach(),
            "log_term_mu": terms_mu["log_term"].detach(),
            "cost_total_rate_mu": terms_mu["cost_total_rate"].detach(),
            "c_impact_mu": terms_mu["c_impact"].detach(),
            "pen_cash_mu": terms_mu["pen_cash"].detach(),
            "pen_dd_mu": terms_mu["pen_dd"].detach(),
            "pen_turnover_mu": terms_mu["pen_turnover"].detach(),
            "drawdown_mu": terms_mu["drawdown"].detach(),
            "risk_abs_exposure": risk_abs_exposure.detach(),
            "risk_abs_exposure_mu": terms_mu["risk_abs_exposure"].detach(),
            "long_exposure": long_exposure.detach(),
            "long_exposure_mu": terms_mu["long_exposure"].detach(),
            "net_risk_exposure": torch.sum(w_risk, dim=-1, keepdim=True).detach(),
            "net_risk_exposure_mu": terms_mu["net_risk_exposure"].detach(),
            "max_abs_weight": max_abs_weight.detach(),
            "max_abs_weight_mu": terms_mu["max_abs_weight"].detach(),
            "weight_concentration": weight_concentration.detach(),
            "weight_concentration_mu": terms_mu["weight_concentration"].detach(),
            "selection_ic": selection_diag["selection_ic"].detach(),
            "selection_rank_ic": selection_diag["selection_rank_ic"].detach(),
            "topk_hit_rate": selection_diag["topk_hit_rate"].detach(),
            "top_bottom_spread": selection_diag["top_bottom_spread"].detach(),
            "active_assets": selection_diag["active_assets"].detach(),
            "long_score_dispersion": selection_diag["long_score_dispersion"].detach(),
            "selection_signal_active": selection_diag[
                "selection_signal_active"
            ].detach(),
            "S_real_gap": torch.abs(S_real - S_real_mu).detach(),
            "turnover_gap": torch.abs(turnover_sample - turnover_mu).detach(),
            "cash_gap": torch.abs(cash_sample - cash_mu).detach(),
            "s_gap": torch.abs(s - s_mu).detach(),
            "reward_env_gap": torch.abs(r_env - terms_mu["reward_env"]).detach(),
            "log_term_gap": torch.abs(info["log_term"] - terms_mu["log_term"]).detach(),
            "gross_return_gap": torch.abs(gross_return - terms_mu["gross_return"]).detach(),
            "done": next_state.done.detach(),
            "log_term": info["log_term"].detach(),
            "cost_total_rate": info["cost_total_rate"].detach(),
            "c_impact": info["c_impact"].detach(),
            "pen_cash": info["pen_cash"].detach(),
            "pen_dd": info["pen_dd"].detach(),
            "pen_turnover": info["pen_turnover"].detach(),
            "cash_age": info["cash_age"].detach(),
            "turnover": turnover_sample.detach(),
            "turnover_one_way": info["turnover_one_way"].detach(),
            "drawdown": info["drawdown"].detach(),
            "W_peak": info["W_peak"].detach(),
            "liquidity_clip_fraction": info["liquidity_clip_fraction"].detach(),
            "liquidity_max_participation": info["liquidity_max_participation"].detach(),
            "sigma_a": sigma_a.detach(),
            "market_aux_target": aux_target.detach(),
            "market_aux_mask": aux_mask.detach(),
        }
        if raw_market_state_summary is not None:
            entry["market_state_summary"] = raw_market_state_summary.detach()
        buffer.add(entry)
        state = next_state

    # bootstrap V(s_T)
    xT, zT = build_xz(state)
    hT = build_h_from_xz(xT, zT, patchtst, cfg, market_state_stats)
    _, _, vT = policy(hT)
    buffer.compute_gae(cfg.gamma, cfg.gae_lambda, vT.detach())

    env.state = state
    return buffer, weights_log


def ppo_update(
    policy: ActorCritic,
    patchtst: PatchTST,
    asset_scorer: AssetScorer,
    opt: torch.optim.Optimizer,
    buf: RolloutBuffer,
    cfg: Config,
    market_aux_heads: MarketAuxHeads | None = None,
    market_state_stats: MarketStateStats | None = None,
) -> Dict[str, float]:
    """Optimize clipped PPO policy/value objectives over shuffled rollout batches."""
    loss_pi_total = 0.0
    loss_v_total = 0.0
    entropy_total = 0.0
    approx_kl_total = 0.0
    clip_fraction_total = 0.0
    explained_var_total = 0.0
    scorer_rank_loss_total = 0.0
    scorer_anchor_loss_total = 0.0
    scorer_residual_abs_total = 0.0
    market_aux_total = 0.0
    market_aux_return_total = 0.0
    market_aux_vol_total = 0.0
    market_aux_corr_total = 0.0
    market_aux_valid_total = 0.0
    kl_early_stop_count = 0
    kl_stop_value = 0.0
    n_batches = 0

    policy.train()
    patchtst.train()
    if cfg.selection_score_mode in {"learned", "hybrid"}:
        asset_scorer.train()
    else:
        asset_scorer.eval()

    for _ in range(cfg.ppo_epochs):
        for mb in buf.iter_minibatches(cfg.minibatch_size):
            x = mb["x"]
            z = mb["z"]
            a = mb["a"]
            old_logp = mb["logp"]
            adv = mb["adv"]
            ret = mb["ret"]

            adv = (adv - adv.mean()) / (
                adv.std(unbiased=False) + 1e-8
            )

            h = build_h_from_xz(x, z, patchtst, cfg, market_state_stats)
            if cfg.selection_score_mode == "learned":
                selection_scores = asset_scorer(x, z)
                scorer_rank_loss = cross_sectional_rank_loss(
                    selection_scores,
                    mb["r_next"],
                )
                scorer_anchor_loss = x.new_zeros(())
                scorer_residual_abs = x.new_zeros(())
            elif cfg.selection_score_mode == "hybrid":
                residual = torch.tanh(asset_scorer(x, z))
                selection_scores = (
                    mb["base_selection_scores"]
                    + cfg.scorer_residual_scale * residual
                )
                scorer_rank_loss = cross_sectional_rank_loss(
                    selection_scores,
                    mb["r_next"],
                )
                scorer_anchor_loss = residual.square().mean()
                scorer_residual_abs = residual.abs().mean()
            elif cfg.selection_score_mode == "external":
                selection_scores = mb["selection_scores"]
                scorer_rank_loss = x.new_zeros(())
                scorer_anchor_loss = x.new_zeros(())
                scorer_residual_abs = x.new_zeros(())
            else:
                selection_scores = None
                scorer_rank_loss = x.new_zeros(())
                scorer_anchor_loss = x.new_zeros(())
                scorer_residual_abs = x.new_zeros(())
            mu_a, sigma_a, v = policy(h)
            mu_a_eff = apply_selection_bias_to_action(
                mu_a,
                selection_scores=selection_scores,
                selection_bias_scale=cfg.selection_bias_scale,
            )

            logp = gaussian_logprob(a, mu_a_eff, sigma_a)
            log_ratio = logp - old_logp
            ratio = torch.exp(log_ratio)

            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv
            loss_pi = -torch.min(surr1, surr2).mean()

            ent = gaussian_entropy(sigma_a).sum(-1, keepdim=True)
            loss_pi = loss_pi - cfg.ent_coef * ent.mean()

            loss_v = cfg.vf_coef * ((v - ret) ** 2).mean()

            if market_aux_heads is not None and cfg.market_aux_enabled:
                aux_pred = market_aux_heads(patchtst(x))
                aux_target = mb["market_aux_target"]
                aux_mask = mb["market_aux_mask"]
                aux_errors = (
                    torch.nn.functional.smooth_l1_loss(
                        aux_pred[:, 0:1], aux_target[:, 0:1], reduction="none"
                    ),
                    (aux_pred[:, 1:2] - aux_target[:, 1:2]).square(),
                    (aux_pred[:, 2:3] - aux_target[:, 2:3]).square(),
                )
                aux_losses = []
                for error, valid in zip(aux_errors, aux_mask.split(1, dim=-1)):
                    aux_losses.append((error * valid).sum() / valid.sum().clamp_min(1.0))
                market_aux_return = aux_losses[0]
                market_aux_vol = aux_losses[1]
                market_aux_corr = aux_losses[2]
                market_aux_loss = (
                    cfg.market_aux_return_coef * market_aux_return
                    + cfg.market_aux_vol_coef * market_aux_vol
                    + cfg.market_aux_corr_coef * market_aux_corr
                )
                market_aux_valid = aux_mask.mean()
            else:
                market_aux_return = x.new_zeros(())
                market_aux_vol = x.new_zeros(())
                market_aux_corr = x.new_zeros(())
                market_aux_loss = x.new_zeros(())
                market_aux_valid = x.new_zeros(())

            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            clip_fraction = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean()
            ret_var = torch.var(ret, unbiased=False)
            explained_var = 1.0 - torch.var(
                ret - v,
                unbiased=False,
            ) / (ret_var + 1e-8)

            approx_kl_value = float(approx_kl.detach().cpu())
            if cfg.target_kl > 0.0 and approx_kl_value > cfg.target_kl:
                kl_early_stop_count += 1
                kl_stop_value = max(kl_stop_value, approx_kl_value)
                break

            loss = (
                loss_pi
                + loss_v
                + market_aux_loss
                + cfg.scorer_rank_coef * scorer_rank_loss
                + cfg.scorer_anchor_coef * scorer_anchor_loss
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            trainable_parameters = list(policy.parameters()) + list(patchtst.parameters())
            if cfg.selection_score_mode in {"learned", "hybrid"}:
                trainable_parameters += list(asset_scorer.parameters())
            torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
            opt.step()

            loss_pi_total += float(loss_pi.detach().cpu())
            loss_v_total += float(loss_v.detach().cpu())
            entropy_total += float(ent.mean().detach().cpu())
            approx_kl_total += float(approx_kl.detach().cpu())
            clip_fraction_total += float(clip_fraction.detach().cpu())
            explained_var_total += float(explained_var.detach().cpu())
            scorer_rank_loss_total += float(scorer_rank_loss.detach().cpu())
            scorer_anchor_loss_total += float(scorer_anchor_loss.detach().cpu())
            scorer_residual_abs_total += float(scorer_residual_abs.detach().cpu())
            market_aux_total += float(market_aux_loss.detach().cpu())
            market_aux_return_total += float(market_aux_return.detach().cpu())
            market_aux_vol_total += float(market_aux_vol.detach().cpu())
            market_aux_corr_total += float(market_aux_corr.detach().cpu())
            market_aux_valid_total += float(market_aux_valid.detach().cpu())
            n_batches += 1

        if kl_early_stop_count:
            break

    n_batches = max(n_batches, 1)
    return {
        "loss_pi": loss_pi_total / n_batches,
        "loss_v": loss_v_total / n_batches,
        "policy_entropy": entropy_total / n_batches,
        "approx_kl": approx_kl_total / n_batches,
        "clip_fraction": clip_fraction_total / n_batches,
        "value_explained_var": explained_var_total / n_batches,
        "scorer_rank_loss": scorer_rank_loss_total / n_batches,
        "scorer_anchor_loss": scorer_anchor_loss_total / n_batches,
        "scorer_residual_abs": scorer_residual_abs_total / n_batches,
        "market_aux_loss": market_aux_total / n_batches,
        "market_aux_return_loss": market_aux_return_total / n_batches,
        "market_aux_vol_loss": market_aux_vol_total / n_batches,
        "market_aux_corr_loss": market_aux_corr_total / n_batches,
        "market_aux_valid_frac": market_aux_valid_total / n_batches,
        "kl_early_stop_count": float(kl_early_stop_count),
        "kl_stop_value": kl_stop_value,
    }

class EarlyStopper:
    def __init__(self, patience: int, sigma_th: float, turn_th: float, cost_ratio_th: float, cash_ratio_th: float):
        self.patience = patience
        self.bad = 0
        self.sigma_th = sigma_th
        self.turn_th = turn_th
        self.cost_ratio_th = cost_ratio_th
        self.cash_ratio_th = cash_ratio_th

    def update(self, logs: Dict[str, float]) -> bool:
        cond_sigma = logs["sigma_stat"] <= self.sigma_th
        cond_turn = logs["turnover_mean"] <= self.turn_th
        cond_cost_dom = logs["cost_total_rate_mean"] >= self.cost_ratio_th * (abs(logs["log_term_mean"]) + EPS)
        cond_cash_dom = logs["pen_cash_mean"] >= self.cash_ratio_th * (abs(logs["log_term_mean"]) + EPS)
        if cond_sigma or cond_turn or cond_cost_dom or cond_cash_dom:
            self.bad += 1
        else:
            self.bad = 0
        return self.bad >= self.patience
