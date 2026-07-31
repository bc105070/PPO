from __future__ import annotations

"""Training, deterministic sequential backtesting, and command-line orchestration.

Training samples randomized historical episodes; backtesting instead walks the
complete evaluation timeline in chronological order. Both share exactly the
same feature, execution, and reward implementations.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import polars as pl
import torch

from .baselines import run_baseline_suite
from .config import Config, validate_config
from .data import build_feature_tensor, load_aligned_selection_scores, load_market_data
from .env import VectorizedPortfolioEnv
from .models import ActorCritic, AssetScorer, MarketAuxHeads, PatchTST
from .portfolio import apply_selection_bias_to_action, execute_weights_with_costs, knobs_to_weights, portfolio_weights_from_shares
from .ppo import (
    MARKET_STATE_STAT_NAMES,
    MARKET_STATE_STATS_DIM,
    build_h_from_xz,
    build_market_state_summary,
    build_xz,
    collect_rollout,
    compute_selection_diagnostics,
    fit_market_aux_target_stats,
    fit_market_state_stats,
    normalize_market_state_summary,
    ppo_update,
)
from .provenance import experiment_manifest, write_manifest
from .reporting import compute_eval_metrics, make_report
from .reward import compute_reward_terms
from .utils import gaussian_entropy, set_seed


def linear_anneal(start: float, end: float, step: int, total_steps: int) -> float:
    """Interpolate a scheduled coefficient while clamping to its valid range."""
    if total_steps <= 0:
        return end
    frac = min(max(step / float(total_steps), 0.0), 1.0)
    return float(start + frac * (end - start))


def train(cfg: Config) -> None:
    """Fit PatchTST/PPO on causal training data and save auditable artifacts."""
    validate_config(cfg, for_training=True)
    device = torch.device(cfg.device)
    set_seed(cfg.seed)

    # Scorer outputs are aligned with an explicit lag before the environment
    # can expose them to the policy at a decision timestamp.
    prices, returns, volumes = load_market_data(cfg.data_path)
    features = build_feature_tensor(prices, returns, cfg)
    n_assets = prices.shape[1]
    selection_scores = load_aligned_selection_scores(
        cfg.data_path,
        cfg.selection_score_path
        if cfg.selection_score_mode in {"external", "hybrid"}
        else None,
        cfg.selection_score_key,
        n_assets,
        lag=cfg.selection_score_lag,
    )

    env = VectorizedPortfolioEnv(
        prices,
        features,
        returns,
        volumes,
        cfg,
        device,
        selection_scores=selection_scores,
    )
    patchtst = PatchTST(
        D_MODEL=cfg.d_model,
        PATCH_LEN=cfg.patch_len,
        N_HEADS=cfg.n_heads,
        N_LAYERS=cfg.n_layers,
        pooling=cfg.patch_pooling,
        market_window_norm=cfg.market_window_norm,
    ).to(device)
    asset_scorer = AssetScorer().to(device)
    market_aux_heads = (
        MarketAuxHeads(cfg.d_model).to(device)
        if cfg.market_aux_enabled
        else None
    )
    # Fit normalizers only on training arrays; checkpoints reuse them unchanged
    # in evaluation so test-period distributional information cannot leak in.
    market_aux_stats = None
    if cfg.market_aux_enabled:
        with torch.no_grad():
            market_aux_stats = fit_market_aux_target_stats(
                torch.tensor(returns, device=device),
                cfg.market_aux_return_horizon,
                cfg.market_aux_vol_horizon,
                cfg.market_aux_corr_horizon,
            )
    market_state_stats = None
    if cfg.market_state_stats_enabled:
        with torch.no_grad():
            market_state_stats = fit_market_state_stats(
                torch.as_tensor(features, device=device),
                cfg.win_len,
                cfg.market_state_recent_window,
            )

    internal_dim = 3 * n_assets + 5
    H = cfg.d_model + internal_dim + (
        MARKET_STATE_STATS_DIM if cfg.market_state_stats_enabled else 0
    )
    D = 2 * n_assets + 2
    policy = ActorCritic(H=H, D=D, cfg=cfg).to(device)

    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(
        cfg.run_dir / "training_manifest_start.json",
        experiment_manifest(
            cfg,
            phase="training_started",
            market_data_path=cfg.data_path,
        ),
    )
    logs: List[Dict[str, float]] = []

    env.reset()
    # Materialize LazyLinear params before creating optimizer
    with torch.no_grad():
        x0, z0 = build_xz(env.state)
        _ = patchtst(x0)
        _ = build_h_from_xz(x0, z0, patchtst, cfg, market_state_stats)
        _ = asset_scorer(x0, z0)
        if cfg.selection_score_mode == "hybrid":
            output_layer = asset_scorer.mlp[-1]
            output_layer.weight.zero_()
            output_layer.bias.zero_()
        if cfg.selection_score_mode in {"none", "external"}:
            for parameter in asset_scorer.parameters():
                parameter.requires_grad_(False)

    optimizer_parameters = list(policy.parameters()) + list(patchtst.parameters())
    if market_aux_heads is not None:
        optimizer_parameters += list(market_aux_heads.parameters())
    if cfg.selection_score_mode in {"learned", "hybrid"}:
        optimizer_parameters += list(asset_scorer.parameters())
    opt = torch.optim.Adam(optimizer_parameters, lr=cfg.lr)

    stopper = None  # disable early stop for longer training
    lam_short = cfg.short_lambda_init
    ent_coef_start = cfg.ent_coef
    sigma_max_start = cfg.sigma_max

    for iter_k in range(cfg.max_iters):
        cfg.ent_coef = linear_anneal(ent_coef_start, cfg.ent_coef_final, iter_k, cfg.anneal_iters)
        cfg.sigma_max = linear_anneal(sigma_max_start, cfg.sigma_max_final, iter_k, cfg.anneal_iters)
        track_w = cfg.log_weights_every > 0 and (iter_k % cfg.log_weights_every == 0)
        buf, w_log = collect_rollout(
            env,
            policy,
            patchtst,
            asset_scorer,
            cfg,
            lam_short=lam_short,
            track_weights=track_w,
            market_aux_stats=market_aux_stats,
            market_state_stats=market_state_stats,
        )
        # Optional dual ascent for legacy short-target experiments.
        # By default short_target_frac=0, so shorting remains a capability rather than a forced target.
        g_mean = (buf.mean("S_target") - buf.mean("S_real")).item()
        lam_short = float(np.clip(lam_short + cfg.short_lambda_lr * g_mean, 0.0, cfg.short_lambda_max))

        log = {
            "iter": iter_k,
            "reward_mean": buf.mean("r").item(),
            "log_term_mean": buf.mean("log_term").item(),
            "cost_total_rate_mean": buf.mean("cost_total_rate").item(),
            "c_impact_mean": buf.mean("c_impact").item(),
            "pen_cash_mean": buf.mean("pen_cash").item(),
            "pen_dd_mean": buf.mean("pen_dd").item(),
            "pen_turnover_mean": buf.mean("pen_turnover").item(),
            "turnover_mean": buf.mean("turnover").item(),
            "turnover_one_way_mean": buf.mean("turnover_one_way").item(),
            "liquidity_clip_fraction_mean": buf.mean("liquidity_clip_fraction").item(),
            "liquidity_max_participation_mean": buf.mean("liquidity_max_participation").item(),
            "drawdown_mean": buf.mean("drawdown").item(),
            "sigma_stat": buf.median("sigma_a").item(),
            "sigma_max_current": cfg.sigma_max,
            "ent_coef_current": cfg.ent_coef,
            "reward_env_mean": buf.mean("r_env").item(),
            "reward_env_mu_mean": buf.mean("r_env_mu").item(),
            "reward_env_gap_mean": buf.mean("reward_env_gap").item(),
            "log_term_mu_mean": buf.mean("log_term_mu").item(),
            "log_term_gap_mean": buf.mean("log_term_gap").item(),
            "gross_return_mean": buf.mean("gross_return").item(),
            "gross_return_mu_mean": buf.mean("gross_return_mu").item(),
            "gross_return_gap_mean": buf.mean("gross_return_gap").item(),
            "cost_total_rate_mu_mean": buf.mean("cost_total_rate_mu").item(),
            "c_impact_mu_mean": buf.mean("c_impact_mu").item(),
            "pen_cash_mu_mean": buf.mean("pen_cash_mu").item(),
            "pen_dd_mu_mean": buf.mean("pen_dd_mu").item(),
            "pen_turnover_mu_mean": buf.mean("pen_turnover_mu").item(),
            "pen_short_mean": buf.mean("pen_short").item(),
            "pen_sep_mean": buf.mean("pen_sep").item(),
            "S_real_mean": buf.mean("S_real").item(),
            "S_real_mu_mean": buf.mean("S_real_mu").item(),
            "S_target_mean": buf.mean("S_target").item(),
            "g_short_mean": buf.mean("g_short").item(),
            "overlap_mean": buf.mean("overlap").item(),
            "s_mean": buf.mean("s").item(),
            "s_mu_mean": buf.mean("s_mu").item(),
            "c_mean": buf.mean("c").item(),
            "cash_sample_mean": buf.mean("cash_sample").item(),
            "cash_mu_mean": buf.mean("cash_mu").item(),
            "turnover_mu_mean": buf.mean("turnover_mu").item(),
            "S_real_gap_mean": buf.mean("S_real_gap").item(),
            "turnover_gap_mean": buf.mean("turnover_gap").item(),
            "cash_gap_mean": buf.mean("cash_gap").item(),
            "s_gap_mean": buf.mean("s_gap").item(),
            "risk_abs_exposure_mean": buf.mean("risk_abs_exposure").item(),
            "risk_abs_exposure_mu_mean": buf.mean("risk_abs_exposure_mu").item(),
            "long_exposure_mean": buf.mean("long_exposure").item(),
            "long_exposure_mu_mean": buf.mean("long_exposure_mu").item(),
            "net_risk_exposure_mean": buf.mean("net_risk_exposure").item(),
            "net_risk_exposure_mu_mean": buf.mean("net_risk_exposure_mu").item(),
            "max_abs_weight_mean": buf.mean("max_abs_weight").item(),
            "max_abs_weight_mu_mean": buf.mean("max_abs_weight_mu").item(),
            "weight_concentration_mean": buf.mean("weight_concentration").item(),
            "weight_concentration_mu_mean": buf.mean("weight_concentration_mu").item(),
            "selection_ic_mean": buf.mean("selection_ic").item(),
            "selection_rank_ic_mean": buf.mean("selection_rank_ic").item(),
            "topk_hit_rate_mean": buf.mean("topk_hit_rate").item(),
            "top_bottom_spread_mean": buf.mean("top_bottom_spread").item(),
            "active_assets_mean": buf.mean("active_assets").item(),
            "long_score_dispersion_mean": buf.mean("long_score_dispersion").item(),
            "selection_signal_active_mean": buf.mean(
                "selection_signal_active"
            ).item(),
            "short_lambda": lam_short,
            "short_g_mean": g_mean,
        }
        if cfg.market_state_stats_enabled:
            assert market_state_stats is not None
            raw_summary_mean = buf.stacked("market_state_summary").mean(dim=(0, 1))
            normalized_summary_mean = normalize_market_state_summary(
                raw_summary_mean,
                market_state_stats,
            )
            for name, raw_value, normalized_value in zip(
                MARKET_STATE_STAT_NAMES,
                raw_summary_mean.detach().cpu().tolist(),
                normalized_summary_mean.detach().cpu().tolist(),
            ):
                log[f"market_state_{name}_mean"] = raw_value
                log[f"market_state_{name}_z_mean"] = normalized_value

        losses = ppo_update(
            policy,
            patchtst,
            asset_scorer,
            opt,
            buf,
            cfg,
            market_aux_heads=market_aux_heads,
            market_state_stats=market_state_stats,
        )
        log.update(losses)

        logs.append(log)
        pl.DataFrame(logs).write_csv(cfg.run_dir / "logs.csv")

        # simple console progress
        msg = f"[iter {iter_k}] reward={log['reward_mean']:.4f} env={log['reward_env_mean']:.4f} shortλ={log['short_lambda']:.3f} S_real={log['S_real_mean']:.4f} target={log['S_target_mean']:.4f} cost={log['cost_total_rate_mean']:.6f} turnover={log['turnover_mean']:.4f} sigma_med={log['sigma_stat']:.4f} sel_ic={log['selection_ic_mean']:.4f} rank_ic={log['selection_rank_ic_mean']:.4f} scorer_res={log.get('scorer_residual_abs', 0.0):.4f}"
        if track_w and w_log:
            w_arr = np.stack(w_log, axis=0)
            w_mean = w_arr.mean(axis=0)
            msg += f" | w_mean_first3={w_mean[:3]}"
            np.save(cfg.run_dir / f"weights_iter_{iter_k}.npy", w_arr)
        print(msg, flush=True)

        if stopper:
            if stopper.update(log):
                break

    # save checkpoint
    saved_cfg = dict(cfg.__dict__)
    saved_cfg["ent_coef_start"] = ent_coef_start
    saved_cfg["sigma_max_start"] = sigma_max_start
    ckpt = {
        "policy": policy.state_dict(),
        "patchtst": patchtst.state_dict(),
        "asset_scorer": asset_scorer.state_dict(),
        "market_aux_heads": (
            market_aux_heads.state_dict()
            if market_aux_heads is not None
            else None
        ),
        "market_aux_target_stats": (
            {
                "mean": market_aux_stats[0].detach().cpu(),
                "std": market_aux_stats[1].detach().cpu(),
            }
            if market_aux_stats is not None
            else None
        ),
        "market_state_stats": (
            {
                "mean": market_state_stats[0].detach().cpu(),
                "std": market_state_stats[1].detach().cpu(),
            }
            if market_state_stats is not None
            else None
        ),
        "cfg": saved_cfg,
        "lam_short_final": lam_short,
    }
    torch.save(ckpt, cfg.run_dir / "checkpoint.pt")
    write_manifest(
        cfg.run_dir / "training_manifest.json",
        experiment_manifest(
            cfg,
            phase="training_completed",
            market_data_path=cfg.data_path,
            checkpoint_path=cfg.run_dir / "checkpoint.pt",
            result_path=cfg.run_dir / "logs.csv",
        ),
    )

    make_report(cfg.run_dir, cfg.run_dir / "plots", cfg)

    # Auto backtest after training (sequential, full dataset) + extra eval plots
    run_backtest(cfg, ckpt_path=cfg.run_dir / "checkpoint.pt")


# ----------------------------------------------------------------------------- 
# Backtest (sequential, full dataset, no resampling)
# -----------------------------------------------------------------------------

@torch.no_grad()
def run_backtest(cfg: Config, ckpt_path: Path | None = None) -> None:
    """Replay a checkpoint sequentially with deterministic mean actions.

    The state at t ends at t-1, execution occurs at t, and returns[t+1] settle
    wealth. This is deliberately separate from random training episodes.
    """
    device = torch.device(cfg.device)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    # Reconstruct the trained model contract from checkpoint values rather than
    # evaluating with CLI defaults that could alter the learned state space.
    ckpt_file = ckpt_path or (cfg.run_dir / "checkpoint.pt")
    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
    saved_cfg = ckpt.get("cfg", cfg.__dict__)

    for feature_name in (
        "feat_window_short",
        "feat_window_long",
        "feat_mom_window",
        "feat_ema_fast",
        "feat_ema_slow",
        "feat_rsi_window",
    ):
        setattr(cfg, feature_name, saved_cfg.get(feature_name, getattr(cfg, feature_name)))
    cfg.market_window_norm = saved_cfg.get(
        "market_window_norm", cfg.market_window_norm
    )
    cfg.market_state_stats_enabled = saved_cfg.get(
        "market_state_stats_enabled", cfg.market_state_stats_enabled
    )
    cfg.market_state_recent_window = saved_cfg.get(
        "market_state_recent_window", cfg.market_state_recent_window
    )

    eval_data_path = cfg.test_data_path or cfg.data_path
    prices, returns, volumes = load_market_data(eval_data_path)
    features = build_feature_tensor(prices, returns, cfg)
    n_assets = prices.shape[1]

    # rebuild models using saved hyperparams where available
    d_model = saved_cfg.get("d_model", cfg.d_model)
    patch_len = saved_cfg.get("patch_len", cfg.patch_len)
    n_heads = saved_cfg.get("n_heads", cfg.n_heads)
    n_layers = saved_cfg.get("n_layers", cfg.n_layers)
    cfg.patch_pooling = saved_cfg.get("patch_pooling", cfg.patch_pooling)
    l_max = saved_cfg.get("l_max", cfg.l_max)
    cfg.l_max = l_max
    win_len = saved_cfg.get("win_len", cfg.win_len)
    cfg.win_len = win_len
    cfg.episode_length = saved_cfg.get("episode_length", cfg.episode_length)
    S_MAX = (l_max - 1.0) / 2.0
    # ensure eval uses the same cash penalty settings as training (if saved)
    cfg.cash_tau = saved_cfg.get("cash_tau", cfg.cash_tau)
    cfg.lambda_cash = saved_cfg.get("lambda_cash", cfg.lambda_cash)
    cfg.cash_age_cap = saved_cfg.get("cash_age_cap", cfg.cash_age_cap)
    cfg.lambda_dd = saved_cfg.get("lambda_dd", cfg.lambda_dd)
    cfg.lambda_turnover = saved_cfg.get("lambda_turnover", cfg.lambda_turnover)
    cfg.impact_k = saved_cfg.get("impact_k", cfg.impact_k)
    cfg.impact_alpha = saved_cfg.get("impact_alpha", cfg.impact_alpha)
    cfg.adv_participation_limit = saved_cfg.get("adv_participation_limit", cfg.adv_participation_limit)
    cfg.short_target_frac = saved_cfg.get("short_target_frac", cfg.short_target_frac)
    cfg.s_min_frac = saved_cfg.get("s_min_frac", cfg.s_min_frac)
    cfg.sep_coef = saved_cfg.get("sep_coef", cfg.sep_coef)
    cfg.selection_bias_scale = saved_cfg.get("selection_bias_scale", cfg.selection_bias_scale)
    cfg.selection_topk = saved_cfg.get("selection_topk", cfg.selection_topk)
    cfg.selection_score_mode = saved_cfg.get(
        "selection_score_mode",
        cfg.selection_score_mode,
    )
    if cfg.selection_score_path is None:
        cfg.selection_score_path = saved_cfg.get("selection_score_path")
    cfg.selection_score_key = saved_cfg.get(
        "selection_score_key",
        cfg.selection_score_key,
    )
    cfg.selection_score_lag = saved_cfg.get(
        "selection_score_lag",
        cfg.selection_score_lag,
    )
    cfg.scorer_residual_scale = saved_cfg.get(
        "scorer_residual_scale",
        cfg.scorer_residual_scale,
    )
    cfg.scorer_rank_coef = saved_cfg.get("scorer_rank_coef", cfg.scorer_rank_coef)
    cfg.scorer_anchor_coef = saved_cfg.get(
        "scorer_anchor_coef",
        cfg.scorer_anchor_coef,
    )
    cfg.sigma_min = saved_cfg.get("sigma_min", cfg.sigma_min)
    cfg.sigma_max = saved_cfg.get("sigma_max", cfg.sigma_max)
    s_min_frac = cfg.s_min_frac
    validate_config(cfg, for_training=False)
    lam_short = float(
        ckpt.get(
            "lam_short_final",
            saved_cfg.get("short_lambda_init", cfg.short_lambda_init),
        )
    )
    aligned_selection_scores = load_aligned_selection_scores(
        eval_data_path,
        cfg.selection_score_path
        if cfg.selection_score_mode in {"external", "hybrid"}
        else None,
        cfg.selection_score_key,
        n_assets,
        lag=cfg.selection_score_lag,
    )

    patchtst = PatchTST(
        D_MODEL=d_model,
        PATCH_LEN=patch_len,
        N_HEADS=n_heads,
        N_LAYERS=n_layers,
        pooling=cfg.patch_pooling,
        market_window_norm=cfg.market_window_norm,
    ).to(device)
    asset_scorer = AssetScorer().to(device)
    with torch.no_grad():
        dummy_x = torch.tensor(features[:win_len], device=device).unsqueeze(0).reshape(1, win_len, -1)
        dummy_w_prev = torch.zeros(1, n_assets + 1, device=device)
        dummy_w_prev[:, 0] = 1.0
        dummy_z = torch.cat([
            dummy_w_prev[:, 1:],
            dummy_w_prev[:, :1],
            torch.zeros(1, 1, device=device),
            torch.zeros(1, 1, device=device),
            torch.zeros(1, 1, device=device),
            torch.zeros(1, 1, device=device),
            torch.zeros(1, n_assets, device=device),
            torch.zeros(1, n_assets, device=device),
        ], dim=-1)
        _ = patchtst(dummy_x)
        _ = asset_scorer(dummy_x, dummy_z)
    patchtst.load_state_dict(ckpt["patchtst"])
    if "asset_scorer" in ckpt:
        asset_scorer.load_state_dict(ckpt["asset_scorer"])

    market_state_stats = None
    if cfg.market_state_stats_enabled:
        saved_market_state_stats = ckpt.get("market_state_stats")
        if saved_market_state_stats is None:
            raise ValueError(
                "This M2.1 checkpoint is missing training-fitted market-state statistics."
            )
        market_state_stats = (
            torch.as_tensor(saved_market_state_stats["mean"], device=device),
            torch.as_tensor(saved_market_state_stats["std"], device=device),
        )

    internal_dim = 3 * n_assets + 5
    H = d_model + internal_dim + (
        MARKET_STATE_STATS_DIM if cfg.market_state_stats_enabled else 0
    )
    D = 2 * n_assets + 2
    policy = ActorCritic(H=H, D=D, cfg=cfg).to(device)
    policy.load_state_dict(ckpt["policy"])

    patchtst.eval()
    asset_scorer.eval()
    policy.eval()

    # initial state
    T = prices.shape[0]
    w_prev = torch.zeros(1, n_assets + 1, device=device)
    w_prev[:, 0] = 1.0
    q_prev = torch.zeros(1, n_assets, device=device)
    W_prev = torch.ones(1, 1, device=device)
    W_peak_prev = torch.ones(1, 1, device=device)
    drawdown_prev = torch.zeros(1, 1, device=device)
    cash_age_prev = torch.zeros(1, 1, device=device)
    turn_prev = torch.zeros(1, 1, device=device)
    cost_ante_prev = torch.zeros(1, n_assets, device=device)
    cost_post_prev = torch.zeros(1, n_assets, device=device)

    logs = []
    weight_list = []
    selection_score_list = []
    timestamps = pd.read_csv(eval_data_path)["timestamp"]

    # Full chronological replay: no resampling and no action stochasticity.
    for t in range(win_len, T - 1):
        price_t = torch.tensor(prices[t], device=device).unsqueeze(0)
        w_prev = portfolio_weights_from_shares(q_prev, price_t, W_prev)
        mkt_window = torch.tensor(features[t - win_len : t], device=device).unsqueeze(0)  # [1,L,N,F]
        state_dummy = type("S", (), {})()
        state_dummy.mkt_window = mkt_window
        state_dummy.w_prev = w_prev
        state_dummy.W_prev = W_prev
        state_dummy.W_peak_prev = W_peak_prev
        state_dummy.drawdown_prev = drawdown_prev
        state_dummy.cash_age_prev = cash_age_prev
        state_dummy.turn_prev = turn_prev
        state_dummy.cost_ante_prev = cost_ante_prev
        state_dummy.cost_post_prev = cost_post_prev

        x, z = build_xz(state_dummy)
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
        if cfg.selection_score_mode == "learned":
            selection_scores = asset_scorer(x, z)
        elif cfg.selection_score_mode == "hybrid":
            base_scores = torch.tensor(
                aligned_selection_scores[t],
                device=device,
            ).unsqueeze(0)
            residual = torch.tanh(asset_scorer(x, z))
            selection_scores = (
                base_scores + cfg.scorer_residual_scale * residual
            )
        elif cfg.selection_score_mode in {"none", "external"}:
            selection_scores = torch.tensor(
                aligned_selection_scores[t],
                device=device,
            ).unsqueeze(0)
        else:
            raise ValueError(
                f"Unsupported selection_score_mode: {cfg.selection_score_mode}"
            )

        mu_a, sigma_a, v = policy(h)
        # Record the policy distribution's uncertainty at this market date.
        # Evaluation still executes the deterministic mean action below.
        policy_entropy = gaussian_entropy(sigma_a).sum(-1, keepdim=True)
        sigma_stat = sigma_a.mean(dim=-1, keepdim=True)
        a = apply_selection_bias_to_action(
            mu_a,
            selection_scores=selection_scores,
            selection_bias_scale=cfg.selection_bias_scale,
        )  # deterministic mean action
        w_target, c, s, tilde_w, p, n = knobs_to_weights(
            a,
            S_MAX=S_MAX,
            s_min_frac=s_min_frac,
            selection_scores=selection_scores,
            selection_topk=cfg.selection_topk,
        )
        w_target_without_direct_selection, *_ = knobs_to_weights(
            mu_a,
            S_MAX=S_MAX,
            s_min_frac=s_min_frac,
            selection_scores=None,
            selection_topk=0,
        )

        r_next = torch.tensor(returns[t + 1], device=device).unsqueeze(0)
        adv_t = torch.tensor(volumes[t], device=device).unsqueeze(0)
        execution = execute_weights_with_costs(
            w_target,
            q_prev,
            price_t,
            W_prev,
            adv_t,
            cfg.impact_k,
            cfg.impact_alpha,
            cfg.adv_participation_limit,
        )
        w_exec = execution.w_exec
        q = execution.q
        dq = execution.dq
        c_post = execution.c_post
        c_ante = execution.c_ante
        c_impact = execution.c_impact
        c_tot = execution.c_tot

        w_exec_risk = w_exec[:, 1:]
        S_real = torch.relu(-w_exec_risk).sum(dim=-1, keepdim=True)
        S_target = cfg.short_target_frac * (1.0 - c)
        overlap = torch.sum(p * n, dim=-1, keepdim=True)
        selection_diag = compute_selection_diagnostics(selection_scores, r_next, w_exec)
        target_execution_gap_l1 = torch.sum(
            torch.abs(w_target - w_exec),
            dim=-1,
            keepdim=True,
        )
        selection_action_shift_l1 = torch.sum(
            torch.abs(a - mu_a),
            dim=-1,
            keepdim=True,
        )
        selection_action_shift_mean_abs = selection_action_shift_l1 / float(
            a.shape[-1]
        )
        selection_target_weight_shift_l1 = torch.sum(
            torch.abs(w_target - w_target_without_direct_selection),
            dim=-1,
            keepdim=True,
        )
        target_risk = w_target[:, 1:]
        executed_risk = w_exec[:, 1:]
        target_gross_exposure = torch.sum(
            torch.abs(target_risk),
            dim=-1,
            keepdim=True,
        )
        executed_gross_exposure = torch.sum(
            torch.abs(executed_risk),
            dim=-1,
            keepdim=True,
        )
        executed_long_exposure = torch.relu(executed_risk).sum(
            dim=-1,
            keepdim=True,
        )
        executed_short_exposure = torch.relu(-executed_risk).sum(
            dim=-1,
            keepdim=True,
        )
        g = torch.sum(w_exec_risk * r_next, dim=-1, keepdim=True)
        gross = 1.0 + g
        c_post = cfg.cost_scale * c_post
        c_ante = cfg.cost_scale * c_ante
        c_impact = cfg.cost_scale * c_impact
        c_tot = cfg.cost_scale * c_tot

        terms = compute_reward_terms(
            W_prev=W_prev,
            W_peak_prev=W_peak_prev,
            gross=gross,
            cost_total=c_tot,
            w_exec=w_exec,
            w_prev=w_prev,
            cash_age_prev=cash_age_prev,
            cfg=cfg,
        )
        w0 = w_exec[:, :1]
        S_gap = S_target - S_real
        pen_short = lam_short * torch.relu(S_gap)
        pen_sep = cfg.sep_coef * overlap
        reward = terms.reward_env - pen_short - pen_sep

        W_next = torch.where(
            terms.bankrupt,
            torch.zeros_like(terms.W_next_raw),
            terms.W_next_raw,
        )
        W_prev = W_next
        weight_list.append(w_exec.squeeze(0).cpu().numpy())
        selection_score_list.append(selection_scores.squeeze(0).cpu().numpy())
        eval_log = {
            "decision_timestamp": timestamps.iloc[t],
            "timestamp": timestamps.iloc[t + 1],
            "wealth": W_prev.item(),
            "reward": reward.item(),
            "reward_env": terms.reward_env.item(),
            "log_term": terms.log_term.item(),
            "gross": gross.item(),
            "bankrupt": bool(terms.bankrupt.item()),
            "cost_total_rate": c_tot.item(),
            "c_impact": c_impact.item(),
            "pen_cash": terms.pen_cash.item(),
            "pen_dd": terms.pen_dd.item(),
            "pen_turnover": terms.pen_turnover.item(),
            "pen_short": pen_short.item(),
            "pen_sep": pen_sep.item(),
            "turnover": terms.turnover_l1.item(),
            "turnover_one_way": terms.turnover_one_way.item(),
            "drawdown": terms.drawdown.item(),
            "W_peak": terms.W_peak_next.item(),
            "cash_age": terms.cash_age.item(),
            "w0": w0.item(),
            "s": s.item(),
            "S_real": S_real.item(),
            "S_target": S_target.item(),
            "overlap": overlap.item(),
            "liquidity_clip_fraction": execution.liquidity_clip_fraction.item(),
            "liquidity_max_participation": execution.liquidity_max_participation.item(),
            "selection_ic": selection_diag["selection_ic"].item(),
            "selection_rank_ic": selection_diag["selection_rank_ic"].item(),
            "topk_hit_rate": selection_diag["topk_hit_rate"].item(),
            "top_bottom_spread": selection_diag["top_bottom_spread"].item(),
            "active_assets": selection_diag["active_assets"].item(),
            "long_score_dispersion": selection_diag["long_score_dispersion"].item(),
            "selection_signal_active": selection_diag[
                "selection_signal_active"
            ].item(),
            "selection_action_shift_l1": selection_action_shift_l1.item(),
            "selection_action_shift_mean_abs": (
                selection_action_shift_mean_abs.item()
            ),
            "selection_target_weight_shift_l1": (
                selection_target_weight_shift_l1.item()
            ),
            "target_execution_gap_l1": target_execution_gap_l1.item(),
            "target_gross_exposure": target_gross_exposure.item(),
            "executed_gross_exposure": executed_gross_exposure.item(),
            "executed_long_exposure": executed_long_exposure.item(),
            "executed_short_exposure": executed_short_exposure.item(),
            "executed_net_exposure": executed_risk.sum().item(),
            "policy_entropy": policy_entropy.item(),
            "sigma_stat": sigma_stat.item(),
        }
        if raw_market_state_summary is not None:
            assert market_state_stats is not None
            normalized_summary = normalize_market_state_summary(
                raw_market_state_summary,
                market_state_stats,
            )
            for name, raw_value, normalized_value in zip(
                MARKET_STATE_STAT_NAMES,
                raw_market_state_summary.squeeze(0).detach().cpu().tolist(),
                normalized_summary.squeeze(0).detach().cpu().tolist(),
            ):
                eval_log[f"market_state_{name}"] = raw_value
                eval_log[f"market_state_{name}_z"] = normalized_value
        logs.append(eval_log)

        if bool(terms.bankrupt.item()):
            break

        # update state
        w_prev = w_exec.detach()
        q_prev = q.detach()
        W_peak_prev = terms.W_peak_next.detach()
        drawdown_prev = terms.drawdown.detach()
        cash_age_prev = terms.cash_age.detach()
        turn_prev = terms.turnover_l1.detach()
        cost_ante_prev = c_ante.detach()
        cost_post_prev = c_post.detach()

    df = pd.DataFrame(logs)
    if weight_list:
        W_arr = np.stack(weight_list, axis=0)
        for i in range(W_arr.shape[1]):
            df[f"w{i}"] = W_arr[:, i]
        np.save(cfg.run_dir / "eval_weights.npy", W_arr)
    if selection_score_list:
        np.save(
            cfg.run_dir / "eval_selection_scores.npy",
            np.stack(selection_score_list, axis=0),
        )
    df.to_csv(cfg.run_dir / "eval.csv", index=False)

    # backtest metrics (daily frequency)
    eval_dir = cfg.run_dir / "eval_plots"
    eval_dir.mkdir(parents=True, exist_ok=True)
    metrics = compute_eval_metrics(df, ann=252.0)
    (eval_dir / "eval_metrics.json").write_text(json.dumps(metrics, indent=2))

    run_baseline_suite(cfg, prices, returns, volumes, timestamps, win_len, cfg.run_dir, device)
    from .validation import main as make_validation_plots

    make_validation_plots(["--run-dir", str(cfg.run_dir)])
    write_manifest(
        cfg.run_dir / "evaluation_manifest.json",
        experiment_manifest(
            cfg,
            phase="evaluation",
            market_data_path=cfg.data_path,
            checkpoint_path=ckpt_file,
            evaluation_data_path=eval_data_path,
            result_path=cfg.run_dir / "eval.csv",
        ),
    )


# ----------------------------------------------------------------------------- 
# CLI
# ----------------------------------------------------------------------------- 

def parse_args(argv: List[str] | None = None) -> Tuple[Config, bool, Path | None]:
    parser = argparse.ArgumentParser(description="PatchTST-PPO demo", allow_abbrev=False)
    parser.add_argument("--data-path", type=Path, default=Config.data_path)
    parser.add_argument("--test-data-path", type=Path, default=Config.test_data_path)
    parser.add_argument("--feature-spec", type=Path, default=Config.feature_spec_path)
    parser.add_argument("--run-dir", type=Path, default=Config.run_dir)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--max-iters", type=int, default=Config.max_iters)
    parser.add_argument("--rollout-len", type=int, default=Config.rollout_len)
    parser.add_argument("--batch-envs", type=int, default=Config.batch_envs)
    parser.add_argument("--ppo-epochs", type=int, default=Config.ppo_epochs)
    parser.add_argument("--minibatch-size", type=int, default=Config.minibatch_size)
    parser.add_argument("--device", type=str, default=Config.device)
    parser.add_argument("--episode-length", type=int, default=Config.episode_length)
    parser.add_argument("--ent-coef", type=float, default=Config.ent_coef)
    parser.add_argument("--ent-coef-final", type=float, default=Config.ent_coef_final)
    parser.add_argument("--sigma-min", type=float, default=Config.sigma_min)
    parser.add_argument("--sigma-max", type=float, default=Config.sigma_max)
    parser.add_argument("--sigma-max-final", type=float, default=Config.sigma_max_final)
    parser.add_argument("--anneal-iters", type=int, default=Config.anneal_iters)
    parser.add_argument(
        "--patch-pooling",
        choices=["mean", "attention"],
        default=Config.patch_pooling,
        help="PatchTST aggregation over temporal patches.",
    )
    parser.add_argument(
        "--market-window-norm",
        choices=["none", "per_window"],
        default=Config.market_window_norm,
        help="Optional normalization using only each historical market window.",
    )
    parser.add_argument(
        "--market-state-stats-enabled",
        action="store_true",
        default=Config.market_state_stats_enabled,
        help="Append training-normalized raw market-regime summaries to the PPO state.",
    )
    parser.add_argument(
        "--market-state-recent-window",
        type=int,
        default=Config.market_state_recent_window,
        help="Historical return window used for M2.1 trend and volatility summaries.",
    )
    parser.add_argument(
        "--market-aux-enabled",
        action="store_true",
        default=Config.market_aux_enabled,
        help="Enable training-only market-state auxiliary losses.",
    )
    parser.add_argument(
        "--market-aux-return-horizon",
        type=int,
        default=Config.market_aux_return_horizon,
    )
    parser.add_argument(
        "--market-aux-vol-horizon",
        type=int,
        default=Config.market_aux_vol_horizon,
    )
    parser.add_argument(
        "--market-aux-corr-horizon",
        type=int,
        default=Config.market_aux_corr_horizon,
    )
    parser.add_argument(
        "--market-aux-return-coef",
        type=float,
        default=Config.market_aux_return_coef,
    )
    parser.add_argument(
        "--market-aux-vol-coef",
        type=float,
        default=Config.market_aux_vol_coef,
    )
    parser.add_argument(
        "--market-aux-corr-coef",
        type=float,
        default=Config.market_aux_corr_coef,
    )
    # portfolio mapping / short controls
    parser.add_argument("--l-max", type=float, default=Config.l_max)
    parser.add_argument("--cash-tau", type=float, default=Config.cash_tau)
    parser.add_argument("--lambda-cash", type=float, default=Config.lambda_cash)
    parser.add_argument("--cash-age-cap", type=int, default=Config.cash_age_cap)
    parser.add_argument("--lambda-dd", type=float, default=Config.lambda_dd)
    parser.add_argument("--lambda-turnover", type=float, default=Config.lambda_turnover)
    parser.add_argument("--cost-scale", type=float, default=Config.cost_scale, help="Scale all transaction costs; use 0 for no-cost ablation")
    parser.add_argument("--impact-k", type=float, default=Config.impact_k)
    parser.add_argument("--impact-alpha", type=float, default=Config.impact_alpha)
    parser.add_argument("--adv-participation-limit", type=float, default=Config.adv_participation_limit, help="Max per-asset trade size as a fraction of current volume; use 0 to disable")
    parser.add_argument("--s-min-frac", type=float, default=Config.s_min_frac)
    parser.add_argument("--short-target-frac", type=float, default=Config.short_target_frac)
    parser.add_argument("--short-lambda-init", type=float, default=Config.short_lambda_init)
    parser.add_argument("--short-lambda-lr", type=float, default=Config.short_lambda_lr)
    parser.add_argument("--short-lambda-max", type=float, default=Config.short_lambda_max)
    parser.add_argument("--sep-coef", type=float, default=Config.sep_coef)
    parser.add_argument("--selection-bias-scale", type=float, default=Config.selection_bias_scale)
    parser.add_argument("--selection-topk", type=int, default=Config.selection_topk)
    parser.add_argument(
        "--selection-score-mode",
        choices=["learned", "none", "external", "hybrid"],
        default=Config.selection_score_mode,
    )
    parser.add_argument(
        "--selection-score-path",
        type=Path,
        default=Config.selection_score_path,
    )
    parser.add_argument(
        "--selection-score-key",
        type=str,
        default=Config.selection_score_key,
    )
    parser.add_argument(
        "--selection-score-lag",
        type=int,
        default=Config.selection_score_lag,
        help="Trading-day lag between scorer feature date and portfolio execution.",
    )
    parser.add_argument(
        "--scorer-residual-scale",
        type=float,
        default=Config.scorer_residual_scale,
    )
    parser.add_argument(
        "--scorer-rank-coef",
        type=float,
        default=Config.scorer_rank_coef,
    )
    parser.add_argument(
        "--scorer-anchor-coef",
        type=float,
        default=Config.scorer_anchor_coef,
    )
    parser.add_argument("--target-kl", type=float, default=Config.target_kl, help="Stop PPO update early when approximate KL exceeds this value; use 0 to disable")
    parser.add_argument("--backtest", action="store_true", help="Run backtest using saved checkpoint")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint path (defaults to run_dir/checkpoint.pt)")
    args, _ = parser.parse_known_args(argv)

    cfg = Config(
        data_path=args.data_path,
        test_data_path=args.test_data_path,
        feature_spec_path=args.feature_spec,
        run_dir=args.run_dir,
        seed=args.seed,
        max_iters=args.max_iters,
        rollout_len=args.rollout_len,
        batch_envs=args.batch_envs,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
        ent_coef=args.ent_coef,
        device=args.device,
        episode_length=args.episode_length,
        sigma_min=args.sigma_min,
        sigma_max=args.sigma_max,
        l_max=args.l_max,
        cash_tau=args.cash_tau,
        lambda_cash=args.lambda_cash,
        cash_age_cap=args.cash_age_cap,
        lambda_dd=args.lambda_dd,
        lambda_turnover=args.lambda_turnover,
        cost_scale=args.cost_scale,
        impact_k=args.impact_k,
        impact_alpha=args.impact_alpha,
        adv_participation_limit=args.adv_participation_limit,
        s_min_frac=args.s_min_frac,
        short_target_frac=args.short_target_frac,
        short_lambda_init=args.short_lambda_init,
        short_lambda_lr=args.short_lambda_lr,
        short_lambda_max=args.short_lambda_max,
        sep_coef=args.sep_coef,
        selection_bias_scale=args.selection_bias_scale,
        selection_topk=args.selection_topk,
        selection_score_mode=args.selection_score_mode,
        selection_score_path=args.selection_score_path,
        selection_score_key=args.selection_score_key,
        selection_score_lag=args.selection_score_lag,
        scorer_residual_scale=args.scorer_residual_scale,
        scorer_rank_coef=args.scorer_rank_coef,
        scorer_anchor_coef=args.scorer_anchor_coef,
        target_kl=args.target_kl,
        ent_coef_final=args.ent_coef_final,
        sigma_max_final=args.sigma_max_final,
        anneal_iters=args.anneal_iters,
        patch_pooling=args.patch_pooling,
        market_window_norm=args.market_window_norm,
        market_state_stats_enabled=args.market_state_stats_enabled,
        market_state_recent_window=args.market_state_recent_window,
        market_aux_enabled=args.market_aux_enabled,
        market_aux_return_horizon=args.market_aux_return_horizon,
        market_aux_vol_horizon=args.market_aux_vol_horizon,
        market_aux_corr_horizon=args.market_aux_corr_horizon,
        market_aux_return_coef=args.market_aux_return_coef,
        market_aux_vol_coef=args.market_aux_vol_coef,
        market_aux_corr_coef=args.market_aux_corr_coef,
    )
    validate_config(cfg, for_training=not args.backtest)
    return cfg, args.backtest, args.checkpoint


def main(argv: List[str] | None = None) -> None:
    cfg, do_backtest, ckpt_path = parse_args(argv)
    if do_backtest:
        run_backtest(cfg, ckpt_path)
    else:
        train(cfg)


if __name__ == "__main__":
    main()
