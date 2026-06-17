from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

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
    sigma_max_final: float = 0.5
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
