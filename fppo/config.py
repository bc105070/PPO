from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

torch.set_default_dtype(torch.float32)

EPS = 1e-8
EPS_GROSS = 1e-6
EPS_WEALTH = 1e-12
K_CAT = 0.0000265
K_TAF = 0.000166
TAF_CAP = 8.30
DQ_STEP = 1e-4
V_NOM = 100000.0


@dataclass
class Config:
    data_path: Path = Path(os.environ.get("FPPO_DATA_PATH", "data/train.csv"))
    test_data_path: Optional[Path] = None
    feature_spec_path: Path = Path("artifacts/feature_spec.json")
    run_dir: Path = Path("runs/fppo_test")
    seed: int = 42
    max_iters: int = 200
    rollout_len: int = 128
    batch_envs: int = 8
    ppo_epochs: int = 3
    minibatch_size: int = 64
    lr: float = 1e-4
    ent_coef: float = 0.01
    ent_coef_final: float = 0.001
    vf_coef: float = 0.5
    clip_eps: float = 0.2
    target_kl: float = 0.05
    gamma: float = 0.99
    gae_lambda: float = 0.95
    win_len: int = 32
    patch_len: int = 4
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3
    l_max: float = 3
    cash_tau: float = 0.25
    lambda_cash: float = 0.01
    cash_age_cap: int = 64
    lambda_dd: float = 0.05
    lambda_turnover: float = 0.0003
    cost_scale: float = 1.0
    impact_k: float = 1e-3
    impact_alpha: float = 1.0
    adv_participation_limit: float = 0.05
    # ---- short-side controls ----
    s_min_frac: float = 0.0           # allow PPO to choose zero short intensity when shorting is not useful
    short_target_frac: float = 0.0    # optional legacy target; default treats shorting as a learned capability
    short_lambda_init: float = 0.0
    short_lambda_lr: float = 0.05
    short_lambda_max: float = 50.0
    sep_coef: float = 0.001           # p/n overlap penalty coefficient
    sigma_min: float = 0.05
    sigma_max: float = 1.0
    sigma_max_final: float = 0.7
    anneal_iters: int = 200
    patience: int = 3
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    episode_length: int = 64
    log_weights_every: int = 10

    # ---- feature engineering ----
    feat_window_short: int = 5
    feat_window_long: int = 20
    feat_mom_window: int = 20
    feat_ema_fast: int = 12
    feat_ema_slow: int = 26
    feat_rsi_window: int = 14

    # ---- asset-selection controls ----
    selection_bias_scale: float = 0.0
    selection_topk: int = 0
    selection_score_mode: str = "none"
    selection_score_path: Optional[Path] = None
    selection_score_key: str = "ridge"
    # Scores built from date t close data are first tradable at t+1.
    selection_score_lag: int = 1
    scorer_residual_scale: float = 0.25
    scorer_rank_coef: float = 0.05
    scorer_anchor_coef: float = 0.01


def validate_config(cfg: Config, *, for_training: bool = True) -> None:
    positive_ints = {
        "rollout_len": cfg.rollout_len,
        "batch_envs": cfg.batch_envs,
        "ppo_epochs": cfg.ppo_epochs,
        "minibatch_size": cfg.minibatch_size,
        "episode_length": cfg.episode_length,
        "cash_age_cap": cfg.cash_age_cap,
        "win_len": cfg.win_len,
        "patch_len": cfg.patch_len,
        "d_model": cfg.d_model,
        "n_heads": cfg.n_heads,
        "n_layers": cfg.n_layers,
    }
    if for_training:
        positive_ints["max_iters"] = cfg.max_iters
    invalid_ints = [name for name, value in positive_ints.items() if value <= 0]
    if invalid_ints:
        raise ValueError(f"Configuration values must be positive: {invalid_ints}")
    if cfg.win_len % cfg.patch_len != 0:
        raise ValueError("win_len must be divisible by patch_len.")
    if cfg.d_model % cfg.n_heads != 0:
        raise ValueError("d_model must be divisible by n_heads.")
    if cfg.win_len // cfg.patch_len > 512:
        raise ValueError("The number of patches exceeds the positional embedding limit.")

    if not 0.0 <= cfg.gamma <= 1.0:
        raise ValueError("gamma must lie in [0, 1].")
    if not 0.0 <= cfg.gae_lambda <= 1.0:
        raise ValueError("gae_lambda must lie in [0, 1].")
    if cfg.lr <= 0.0 or cfg.clip_eps <= 0.0 or cfg.vf_coef < 0.0:
        raise ValueError("lr and clip_eps must be positive; vf_coef must be non-negative.")
    if cfg.target_kl < 0.0:
        raise ValueError("target_kl must be non-negative.")
    if cfg.sigma_min <= 0.0:
        raise ValueError("sigma_min must be positive.")
    if cfg.sigma_max < cfg.sigma_min or cfg.sigma_max_final < cfg.sigma_min:
        raise ValueError("Policy sigma maxima must not be below sigma_min.")
    if cfg.l_max < 1.0:
        raise ValueError("l_max must be at least 1.0.")

    non_negative = {
        "lambda_cash": cfg.lambda_cash,
        "lambda_dd": cfg.lambda_dd,
        "lambda_turnover": cfg.lambda_turnover,
        "cost_scale": cfg.cost_scale,
        "impact_k": cfg.impact_k,
        "adv_participation_limit": cfg.adv_participation_limit,
        "short_target_frac": cfg.short_target_frac,
        "short_lambda_init": cfg.short_lambda_init,
        "short_lambda_lr": cfg.short_lambda_lr,
        "short_lambda_max": cfg.short_lambda_max,
        "sep_coef": cfg.sep_coef,
        "selection_bias_scale": cfg.selection_bias_scale,
        "selection_topk": cfg.selection_topk,
        "selection_score_lag": cfg.selection_score_lag,
        "scorer_residual_scale": cfg.scorer_residual_scale,
        "scorer_rank_coef": cfg.scorer_rank_coef,
        "scorer_anchor_coef": cfg.scorer_anchor_coef,
    }
    invalid_non_negative = [
        name for name, value in non_negative.items() if value < 0
    ]
    if invalid_non_negative:
        raise ValueError(
            f"Configuration values must be non-negative: {invalid_non_negative}"
        )
    if cfg.impact_alpha <= 0.0:
        raise ValueError("impact_alpha must be positive.")
    if not 0.0 <= cfg.s_min_frac <= 1.0:
        raise ValueError("s_min_frac must lie in [0, 1].")
    if cfg.selection_score_mode not in {"none", "learned", "external", "hybrid"}:
        raise ValueError(f"Unsupported selection_score_mode: {cfg.selection_score_mode}")
    if cfg.selection_score_mode in {"external", "hybrid"} and cfg.selection_score_path is None:
        raise ValueError(
            "selection_score_path is required for external and hybrid scorer modes."
        )
