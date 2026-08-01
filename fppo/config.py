from __future__ import annotations

"""Single source of truth for FPPO experiment settings and invariants.

``Config`` is deliberately a dataclass rather than a collection of module-level
globals: each training/checkpoint manifest can serialize the *effective*
configuration that produced an artifact.  Parameters in this file affect the
research protocol, not merely implementation details.  For example, changing
the information window, transaction-cost scale, scorer mode, or evaluation
seed creates a different experiment and should be recorded with its results.

The execution convention used throughout the project is:

    observe rows [t - win_len, t), execute at price[t], settle using t -> t+1.

``validate_config`` protects the shape and economic constraints required by
the downstream model, action mapper, simulator, and PPO update.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

# Keep tensors and persisted checkpoints on one predictable default dtype.
torch.set_default_dtype(torch.float32)

# Numerical safety floors.  They prevent division by zero and log(0), but are
# intentionally tiny so they do not materially alter normal portfolio results.
EPS = 1e-8
EPS_GROSS = 1e-6
EPS_WEALTH = 1e-12

# Execution-cost and accounting constants used in portfolio.py.  ``K_CAT`` and
# ``K_TAF`` are per-share fee rates; ``TAF_CAP`` caps the relevant sell-side
# fee.  These are model assumptions, not data-derived estimates.
K_CAT = 0.0000265
K_TAF = 0.000166
TAF_CAP = 8.30

# Shares are rounded to this increment before execution.  ``V_NOM`` is the
# fixed nominal account value that turns portfolio weights into share amounts;
# wealth scales that nominal value proportionally during a run.
DQ_STEP = 1e-4
V_NOM = 100000.0


@dataclass
class Config:
    """All settings needed to reproduce one FPPO training or backtest run.

    Defaults define a compact development configuration.  Command-line flags
    in ``runner.py`` can override them; the resolved values are saved in the
    checkpoint and provenance manifest.  Do not interpret a default here as
    automatically being the configuration behind every historical artifact.
    """

    # ---- input data, output artifacts, and reproducibility ----
    # ``FPPO_DATA_PATH`` permits a shell/environment override without editing
    # source.  ``test_data_path`` is optional: when absent, backtest reuses the
    # training path (useful only for smoke tests, not final evaluation).
    data_path: Path = Path(os.environ.get("FPPO_DATA_PATH", "data/train.csv"))
    test_data_path: Optional[Path] = None
    feature_spec_path: Path = Path("artifacts/feature_spec.json")
    run_dir: Path = Path("runs/fppo_test")

    # This seed covers Python/NumPy/PyTorch stochasticity in one PPO run.  It
    # does not replace multi-seed evaluation, and it does not cover separately
    # trained external scorer seeds.
    seed: int = 42

    # ---- PPO data collection and optimisation ----
    # ``max_iters`` repeats rollout collection plus PPO updates.  Each rollout
    # contains ``rollout_len * batch_envs`` transitions before minibatching.
    max_iters: int = 200
    rollout_len: int = 128
    batch_envs: int = 8
    ppo_epochs: int = 3
    minibatch_size: int = 64
    lr: float = 1e-4

    # Entropy encourages exploration.  Its coefficient is annealed linearly
    # from ``ent_coef`` to ``ent_coef_final`` over ``anneal_iters``.
    ent_coef: float = 0.01
    ent_coef_final: float = 0.001

    # PPO objective controls: value-loss weight, probability-ratio clipping,
    # KL early-stop threshold, and discounted GAE credit assignment.
    vf_coef: float = 0.5
    clip_eps: float = 0.2
    target_kl: float = 0.05
    gamma: float = 0.99
    gae_lambda: float = 0.95

    # ---- PatchTST market encoder ----
    # The policy observes exactly ``win_len`` historical dates, ending at t-1.
    # ``patch_len`` must divide it, so the encoder can make equal temporal
    # patches without synthetic padding.
    win_len: int = 32
    patch_len: int = 4
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3

    # Mean pooling is the accepted M0 control.  Attention pooling is retained
    # as an ablation; it starts equivalent to mean pooling but did not pass the
    # documented development comparison.
    patch_pooling: str = "mean"

    # M2 feature flag.  ``per_window`` standardizes each feature using only
    # values inside its own historical window, preventing future/split leakage
    # while making the encoder less sensitive to level and scale drift.
    market_window_norm: str = "none"

    # M2.1: preserve raw market-regime information that per-window
    # normalization intentionally removes from the PatchTST input.
    # When enabled, six historical-only regime summaries are standardized with
    # statistics fitted on training windows and appended to the PPO state.
    market_state_stats_enabled: bool = False
    market_state_recent_window: int = 5

    # M3 feature flag.  Auxiliary heads train the PatchTST embedding to predict
    # future market return/volatility/correlation *after* a policy action is
    # formed.  These labels never enter the policy observation or backtest.
    market_aux_enabled: bool = False
    market_aux_return_horizon: int = 5
    market_aux_vol_horizon: int = 10
    market_aux_corr_horizon: int = 10
    market_aux_return_coef: float = 0.02
    market_aux_vol_coef: float = 0.05
    market_aux_corr_coef: float = 0.02

    # ---- portfolio constraints, simulator frictions, and reward shaping ----
    # ``l_max`` bounds the long/short action parameterization.  With l_max=3,
    # portfolio.py maps the short-intensity control to S_MAX=(3-1)/2=1.
    l_max: float = 3

    # A cash position at or above ``cash_tau`` accumulates a duration-based
    # shaping penalty.  This is a training preference, not a market cost.
    cash_tau: float = 0.25
    lambda_cash: float = 0.01
    cash_age_cap: int = 64

    # Drawdown and L1-turnover shaping are subtracted from reward.  Actual
    # transaction fees are separate and are charged once in the wealth ledger.
    lambda_dd: float = 0.05
    lambda_turnover: float = 0.0003

    # ``cost_scale=0`` is a cost-free ablation; 1 is the configured friction
    # model.  Impact grows with traded notional and ADV participation raised to
    # ``impact_alpha``.  The participation cap limits each asset's order size
    # to this fraction of current volume, so targets need not fully execute.
    cost_scale: float = 1.0
    impact_k: float = 1e-3
    impact_alpha: float = 1.0
    adv_participation_limit: float = 0.05

    # ---- short-side controls ----
    # ``s_min_frac=0`` lets the policy choose no short exposure.  It is a
    # fraction of S_MAX, not a direct portfolio weight.
    s_min_frac: float = 0.0
    # Optional legacy constraint: encourage a minimum short fraction.  The
    # default 0 means shorting is a learned capability, never a requirement.
    short_target_frac: float = 0.0
    short_lambda_init: float = 0.0
    short_lambda_lr: float = 0.05
    short_lambda_max: float = 50.0

    # Penalizes overlap between the long and short softmax distributions.  It
    # is an optimisation regularizer; it does not directly alter wealth.
    sep_coef: float = 0.001

    # ---- policy exploration, training horizon, and diagnostics ----
    # The Gaussian actor samples with sigma clipped to this interval.  The
    # maximum is annealed toward ``sigma_max_final`` during training.
    sigma_min: float = 0.05
    sigma_max: float = 1.0
    sigma_max_final: float = 0.7
    anneal_iters: int = 200

    # Retained for compatibility with experiment code; the main runner keeps
    # its early stopper disabled for the current longer-training protocol.
    patience: int = 3

    # Prefer CUDA when available, but the same configuration can be replayed
    # on CPU.  Device choice is included in the manifest because numerical
    # reproducibility can still vary slightly across hardware.
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Training samples random 64-step historical episodes and resets accounts
    # at the boundary.  This is distinct from the continuous annual backtest
    # and is therefore an explicit research-design assumption.
    episode_length: int = 64

    # Write detailed weight snapshots every N training iterations; this affects
    # diagnostics/storage, not the policy objective.
    log_weights_every: int = 10

    # ---- feature engineering ----
    # Causal rolling windows used by ``data.build_feature_tensor``.  They alter
    # the information supplied to PatchTST and must be held fixed in fair model
    # comparisons.
    feat_window_short: int = 5
    feat_window_long: int = 20
    feat_mom_window: int = 20
    feat_ema_fast: int = 12
    feat_ema_slow: int = 26
    feat_rsi_window: int = 14

    # ---- asset-selection controls ----
    # A score can tilt PPO's long/short logits; zero keeps the PPO action mean
    # unchanged even if an external score bundle is loaded.
    selection_bias_scale: float = 0.0

    # If positive and smaller than the asset count, only the scorer's top-k
    # assets remain eligible for the long-side softmax.  Zero disables masking.
    selection_topk: int = 0

    # ``none``: no scorer; ``learned``: train AssetScorer with PPO;
    # ``external``: frozen score bundle; ``hybrid``: frozen bundle plus a
    # trainable residual.  These modes have materially different claims.
    selection_score_mode: str = "none"
    selection_score_path: Optional[Path] = None
    selection_score_key: str = "ridge"

    # Scores built from date t close data are first tradable at t+1.
    selection_score_lag: int = 1

    # Hybrid-mode residual controls.  The rank loss teaches score ordering;
    # the anchor loss keeps the trainable residual from drifting arbitrarily
    # far from the frozen external scorer.
    scorer_residual_scale: float = 0.25
    scorer_rank_coef: float = 0.05
    scorer_anchor_coef: float = 0.01


def validate_config(cfg: Config, *, for_training: bool = True) -> None:
    """Fail early when a configuration would violate a model or protocol rule.

    Validation is called before training and before checkpoint replay.  Its
    purpose is not hyperparameter tuning: it prevents impossible tensor shapes
    (for example, PatchTST heads that cannot split ``d_model``), invalid
    probabilities, and scorer modes lacking their required score artifact.
    """

    # Parameters used as sequence lengths, counts, or horizons must create at
    # least one valid item.  ``max_iters`` is irrelevant for backtest-only use.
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
        "market_aux_return_horizon": cfg.market_aux_return_horizon,
        "market_aux_vol_horizon": cfg.market_aux_vol_horizon,
        "market_aux_corr_horizon": cfg.market_aux_corr_horizon,
        "market_state_recent_window": cfg.market_state_recent_window,
    }
    if for_training:
        positive_ints["max_iters"] = cfg.max_iters
    invalid_ints = [name for name, value in positive_ints.items() if value <= 0]
    if invalid_ints:
        raise ValueError(f"Configuration values must be positive: {invalid_ints}")

    # PatchTST views the window as equal non-overlapping patches, and standard
    # multi-head attention partitions d_model across heads.
    if cfg.win_len % cfg.patch_len != 0:
        raise ValueError("win_len must be divisible by patch_len.")
    if cfg.d_model % cfg.n_heads != 0:
        raise ValueError("d_model must be divisible by n_heads.")
    if cfg.patch_pooling not in {"mean", "attention"}:
        raise ValueError("patch_pooling must be 'mean' or 'attention'.")
    if cfg.market_window_norm not in {"none", "per_window"}:
        raise ValueError("market_window_norm must be 'none' or 'per_window'.")
    if cfg.market_state_recent_window > cfg.win_len:
        raise ValueError("market_state_recent_window must not exceed win_len.")
    if cfg.win_len // cfg.patch_len > 512:
        raise ValueError("The number of patches exceeds the positional embedding limit.")

    # Discounting/GAE are probabilities; a negative learning rate, clipping
    # radius, or value-loss coefficient would make the optimisation invalid.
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

    # Penalties, costs, lags, and loss coefficients may be zero for ablations,
    # but negative values would reverse their intended economic meaning.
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
        "market_aux_return_coef": cfg.market_aux_return_coef,
        "market_aux_vol_coef": cfg.market_aux_vol_coef,
        "market_aux_corr_coef": cfg.market_aux_corr_coef,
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

    # An enabled M3 auxiliary path must contribute at least one non-zero loss.
    if not any(
        coefficient > 0.0
        for coefficient in (
            cfg.market_aux_return_coef,
            cfg.market_aux_vol_coef,
            cfg.market_aux_corr_coef,
        )
    ) and cfg.market_aux_enabled:
        raise ValueError("At least one market auxiliary coefficient must be positive when enabled.")
    if not 0.0 <= cfg.s_min_frac <= 1.0:
        raise ValueError("s_min_frac must lie in [0, 1].")

    # External/hybrid modes need an explicit artifact.  Requiring it here
    # avoids silently falling back to zeros and falsely describing a scorer
    # experiment as scorer-guided.
    if cfg.selection_score_mode not in {"none", "learned", "external", "hybrid"}:
        raise ValueError(f"Unsupported selection_score_mode: {cfg.selection_score_mode}")
    if cfg.selection_score_mode in {"external", "hybrid"} and cfg.selection_score_path is None:
        raise ValueError(
            "selection_score_path is required for external and hybrid scorer modes."
        )
