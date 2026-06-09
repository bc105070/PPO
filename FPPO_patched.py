"""
Runnable PatchTST-PPO implementation derived from PPO.py pseudocode.
Uses synthetic data (test.csv) and writes logs/plots to runs/.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib
import numpy as np
import pandas as pd
import polars as pl
import torch
from numba import njit
from torch import nn
from torch.distributions import Normal

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


torch.set_default_dtype(torch.float32)


EPS = 1e-8
EPS_GROSS = 1e-6  # clamp for 1+g to avoid log of non-positive
EPS_WEALTH = 1e-12  # clamp for wealth to avoid log of non-positive
K_CAT = 0.0000265
K_TAF = 0.000166
TAF_CAP = 8.30
DQ_STEP = 1e-4
V_NOM = 100000.0


@dataclass
class Config:
    data_path: Path = Path("/Users/luozijian/Desktop/PPO/train.csv")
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
    vf_coef: float = 0.5
    clip_eps: float = 0.2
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
    # ---- short-side controls ----
    s_min_frac: float = 0.1           # hard lower bound on s as a fraction of S_MAX
    short_target_frac: float = 0.1  # target realized short exposure as a fraction of (1-c)
    short_lambda_init: float = 0.0
    short_lambda_lr: float = 0.05
    short_lambda_max: float = 50.0
    sep_coef: float = 0.001           # p/n overlap penalty coefficient
    sigma_min: float = 0.05
    sigma_max: float = 1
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


# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------

def ceil_cent(x: torch.Tensor) -> torch.Tensor:
    return torch.ceil(100.0 * x) / 100.0


def round_to_step(q: torch.Tensor, step: float = DQ_STEP) -> torch.Tensor:
    return torch.round(q / step) * step


def gaussian_logprob(a: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    dist = Normal(mu, sigma)
    return dist.log_prob(a).sum(-1, keepdim=True)


def gaussian_entropy(sigma: torch.Tensor) -> torch.Tensor:
    return 0.5 + 0.5 * torch.log(2 * math.pi * sigma * sigma + EPS)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def featurize_all_assets(mkt_window: torch.Tensor) -> torch.Tensor:
    # mkt_window: [B, L, N, F_raw] -> flatten over assets
    B, L, N, F = mkt_window.shape
    return mkt_window.reshape(B, L, N * F)


# -----------------------------------------------------------------------------
# Data loading and features
# -----------------------------------------------------------------------------

def load_market_data(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    df = pl.read_csv(csv_path)
    price_cols = sorted([c for c in df.columns if c.endswith("_price")])
    if not price_cols:
        price_cols = sorted([c for c in df.columns if c.startswith("asset_") and c.endswith("_close")])
    prices = df.select(price_cols).to_numpy().astype(np.float32)

    ret_cols = sorted([c for c in df.columns if c.endswith("_return")])
    if ret_cols:
        rets = df.select(ret_cols).to_numpy().astype(np.float32)
    else:
        rets = np.zeros_like(prices, dtype=np.float32)
        rets[1:] = prices[1:] / prices[:-1] - 1.0
    return prices, rets


@njit
def _rolling_mean_std(series: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    T = series.shape[0]
    roll_mean = np.zeros(T, dtype=np.float32)
    roll_std = np.zeros(T, dtype=np.float32)
    for t in range(T):
        start = 0 if t + 1 < window else t + 1 - window
        count = t - start + 1
        s = 0.0
        for i in range(start, t + 1):
            s += series[i]
        m = s / count
        roll_mean[t] = m
        var = 0.0
        for i in range(start, t + 1):
            diff = series[i] - m
            var += diff * diff
        roll_std[t] = math.sqrt(var / count) if count > 1 else 0.0
    return roll_mean, roll_std


@njit
def build_feature_tensor_numba(returns: np.ndarray, window: int = 5) -> np.ndarray:
    # Backward-compatible wrapper: keep old signature but route to the richer feature builder
    T, N = returns.shape
    dummy_prices = np.ones((T, N), dtype=np.float32)
    return build_feature_tensor_numba_rich(
        dummy_prices,
        returns.astype(np.float32),
        window_short=window,
        window_long=max(window * 4, window + 1),
        mom_window=max(window * 4, window + 1),
        ema_fast=12,
        ema_slow=26,
        rsi_window=14,
    )


@njit
def _rolling_mean(series: np.ndarray, window: int) -> np.ndarray:
    T = series.shape[0]
    out = np.zeros(T, dtype=np.float32)
    for t in range(T):
        start = 0 if t + 1 < window else t + 1 - window
        count = t - start + 1
        s = 0.0
        for i in range(start, t + 1):
            s += series[i]
        out[t] = s / count
    return out


@njit
def _rolling_momentum(returns: np.ndarray, window: int) -> np.ndarray:
    # simple cumulative return over a rolling window: prod(1+r) - 1
    T = returns.shape[0]
    out = np.zeros(T, dtype=np.float32)
    for t in range(T):
        start = 0 if t + 1 < window else t + 1 - window
        prod = 1.0
        for i in range(start, t + 1):
            prod *= (1.0 + returns[i])
        out[t] = prod - 1.0
    return out


@njit
def _ema(series: np.ndarray, span: int) -> np.ndarray:
    T = series.shape[0]
    out = np.zeros(T, dtype=np.float32)
    if span <= 1:
        for t in range(T):
            out[t] = series[t]
        return out
    alpha = 2.0 / (span + 1.0)
    out[0] = series[0]
    for t in range(1, T):
        out[t] = alpha * series[t] + (1.0 - alpha) * out[t - 1]
    return out


@njit
def _rsi_from_returns(returns: np.ndarray, window: int) -> np.ndarray:
    # returns RSI scaled to [-1, 1] via (rsi - 0.5) * 2
    T = returns.shape[0]
    out = np.zeros(T, dtype=np.float32)
    eps = 1e-8
    for t in range(T):
        start = 0 if t + 1 < window else t + 1 - window
        gain = 0.0
        loss = 0.0
        for i in range(start, t + 1):
            r = returns[i]
            if r > 0:
                gain += r
            elif r < 0:
                loss += -r
        denom = gain + loss + eps
        rsi01 = gain / denom  # in [0,1]
        out[t] = (rsi01 - 0.5) * 2.0
    return out


@njit
def build_feature_tensor_numba_rich(
    prices: np.ndarray,
    returns: np.ndarray,
    window_short: int,
    window_long: int,
    mom_window: int,
    ema_fast: int,
    ema_slow: int,
    rsi_window: int,
) -> np.ndarray:
    """Richer per-asset feature tensor.

    Output shape: [T, N, F]
    F features (by index):
      0: return
      1: rolling mean return (short)
      2: rolling std return (short)
      3: rolling mean return (long)
      4: rolling std return (long)
      5: momentum (rolling cum return)
      6: z-score of return vs short window
      7: price / long SMA - 1
      8: EMA fast - EMA slow (normalized by price)
      9: RSI (scaled to [-1,1])
    """
    T, N = returns.shape
    F = 10
    feats = np.zeros((T, N, F), dtype=np.float32)

    for i in range(N):
        r = returns[:, i].astype(np.float32)
        p = prices[:, i].astype(np.float32)

        m_s, s_s = _rolling_mean_std(r, window_short)
        m_l, s_l = _rolling_mean_std(r, window_long)
        mom = _rolling_momentum(r, mom_window)
        sma_p_l = _rolling_mean(p, window_long)
        ema_f = _ema(p, ema_fast)
        ema_l = _ema(p, ema_slow)
        rsi = _rsi_from_returns(r, rsi_window)

        for t in range(T):
            feats[t, i, 0] = r[t]
            feats[t, i, 1] = m_s[t]
            feats[t, i, 2] = s_s[t]
            feats[t, i, 3] = m_l[t]
            feats[t, i, 4] = s_l[t]
            feats[t, i, 5] = mom[t]
            feats[t, i, 6] = (r[t] - m_s[t]) / (s_s[t] + 1e-6)
            feats[t, i, 7] = p[t] / (sma_p_l[t] + 1e-6) - 1.0
            feats[t, i, 8] = (ema_f[t] - ema_l[t]) / (p[t] + 1e-6)
            feats[t, i, 9] = rsi[t]

    return feats


def build_feature_tensor(prices: np.ndarray, returns: np.ndarray, cfg: Config | None = None, window: int = 5) -> np.ndarray:
    """Build market feature tensor.

    If cfg is provided, uses multi-scale / trend features designed to better capture market regime.
    Otherwise falls back to a simple 3-feature tensor controlled by `window`.
    """
    if cfg is None:
        # features: [T, N, 3] = [ret, rolling mean ret, rolling std ret]
        return build_feature_tensor_numba(returns.astype(np.float32), window)

    return build_feature_tensor_numba_rich(
        prices.astype(np.float32),
        returns.astype(np.float32),
        window_short=max(2, int(cfg.feat_window_short)),
        window_long=max(3, int(cfg.feat_window_long)),
        mom_window=max(3, int(cfg.feat_mom_window)),
        ema_fast=max(2, int(cfg.feat_ema_fast)),
        ema_slow=max(3, int(cfg.feat_ema_slow)),
        rsi_window=max(2, int(cfg.feat_rsi_window)),
    )


# -----------------------------------------------------------------------------
# Environment
# -----------------------------------------------------------------------------

@dataclass
class EnvState:
    mkt_window: torch.Tensor  # [B, L, N, F]
    w_prev: torch.Tensor      # [B, N+1]
    q_prev: torch.Tensor      # [B, N]
    W_prev: torch.Tensor      # [B, 1]
    cash_age_prev: torch.Tensor  # [B, 1]
    turn_prev: torch.Tensor      # [B, 1]
    cost_ante_prev: torch.Tensor # [B, N]
    cost_post_prev: torch.Tensor # [B, N]
    r_next: torch.Tensor         # [B, N]
    prices: torch.Tensor         # [B, N]
    done: torch.Tensor           # [B, 1]


class VectorizedPortfolioEnv:
    def __init__(self, prices: np.ndarray, features: np.ndarray, returns: np.ndarray, cfg: Config, device: torch.device):
        self.device = device
        self.prices = torch.tensor(prices, device=device)
        self.features = torch.tensor(features, device=device)
        self.returns = torch.tensor(returns, device=device)
        self.T, self.N = self.prices.shape
        self.B = cfg.batch_envs
        self.win_len = cfg.win_len
        self.episode_length = cfg.episode_length
        self.cash_tau = cfg.cash_tau
        self.lambda_cash = cfg.lambda_cash

        self.ptrs: List[int] = []
        self.step_counts: List[int] = []

        self.base_w = torch.zeros(self.B, self.N + 1, device=device)
        self.base_w[:, 0] = 1.0
        self.w_prev = self.base_w.clone()
        self.q_prev = torch.zeros(self.B, self.N, device=device)
        self.W_prev = torch.ones(self.B, 1, device=device)
        self.cash_age_prev = torch.zeros(self.B, 1, device=device)
        self.turn_prev = torch.zeros(self.B, 1, device=device)
        self.cost_ante_prev = torch.zeros(self.B, self.N, device=device)
        self.cost_post_prev = torch.zeros(self.B, self.N, device=device)
        self.state = None

    def _sample_start(self) -> int:
        # ptr = t, state uses prices[t] and next-period returns[t+1], so require t <= T-3
        return np.random.randint(self.win_len, self.T - 2)

    def reset(self) -> EnvState:
        self.ptrs = [self._sample_start() for _ in range(self.B)]
        self.step_counts = [0 for _ in range(self.B)]
        self.w_prev = self.base_w.clone()
        self.q_prev = torch.zeros_like(self.q_prev)
        self.W_prev = torch.ones_like(self.W_prev)
        self.cash_age_prev = torch.zeros_like(self.cash_age_prev)
        self.turn_prev = torch.zeros_like(self.turn_prev)
        self.cost_ante_prev = torch.zeros_like(self.cost_ante_prev)
        self.cost_post_prev = torch.zeros_like(self.cost_post_prev)
        self.state = self._gather_state(torch.zeros(self.B, 1, device=self.device))
        return self.state

    def _gather_state(self, done_tensor: torch.Tensor) -> EnvState:
        win_list, r_list, p_list = [], [], [] # gather market windows, next returns, and prices for each env in the batch
        #
        for idx in self.ptrs:
            win_list.append(self.features[idx - self.win_len: idx])
            # next-period return for action at time idx (hold from idx -> idx+1)
            r_list.append(self.returns[idx + 1])
            p_list.append(self.prices[idx])
        mkt_window = torch.stack(win_list, dim=0)
        r_next = torch.stack(r_list, dim=0)
        prices = torch.stack(p_list, dim=0)
        return EnvState(
            mkt_window=mkt_window,
            w_prev=self.w_prev,
            q_prev=self.q_prev,
            W_prev=self.W_prev,
            cash_age_prev=self.cash_age_prev,
            turn_prev=self.turn_prev,
            cost_ante_prev=self.cost_ante_prev,
            cost_post_prev=self.cost_post_prev,
            r_next=r_next,
            prices=prices,
            done=done_tensor,
        )

    def step(self, w_exec: torch.Tensor) -> Tuple[EnvState, torch.Tensor, Dict[str, torch.Tensor]]:
        state = self.state
        # Action w_exec is executed at prices[t] and then held over (t -> t+1), receiving returns[t+1].
        w_exec_risk = w_exec[:, 1:]
        g = torch.sum(w_exec_risk * state.r_next, dim=-1, keepdim=True)
        gross = 1.0 + g

        # Transaction costs are treated as true cash losses (additive in wealth space).
        q, dq, c_post, c_ante, c_tot = compute_costs_from_weights(w_exec, state.q_prev, state.prices)

        W_next_raw = state.W_prev * gross - c_tot # true wealth update with costs as cash loss
        bankrupt = W_next_raw <= EPS_WEALTH

        # Net log-wealth change (after transaction costs), safe for non-positive wealth.
        W_next_clamped = torch.clamp(W_next_raw, min=EPS_WEALTH)
        log_term = torch.log(W_next_clamped) - torch.log(state.W_prev + EPS_WEALTH)

        # Optional diagnostics: log gross return (without costs)
        log_gross = torch.log(torch.clamp(gross, min=EPS_GROSS))

        # Cash holding penalty: penalize large cash weights that are held for many consecutive steps.
        w0 = w_exec[:, :1]
        cash_holding = (w0 >= self.cash_tau).float()
        cash_age = cash_holding * (state.cash_age_prev + 1.0)
        pen_cash = self.lambda_cash * w0 * cash_age

        # Reward equals net log-wealth change (after transaction costs) minus shaping penalty.
        reward = log_term - pen_cash
        turnover = torch.sum(torch.abs(w_exec - state.w_prev), dim=-1, keepdim=True)

        # Wealth update uses true cash loss for costs; shaping penalty is not applied to wealth.
        W = torch.where(bankrupt, torch.zeros_like(W_next_raw), W_next_raw)
        done_flags: List[bool] = []
        bankrupt_flags = bankrupt.squeeze(-1).detach().cpu().tolist()
        for i in range(self.B):
            done = (self.ptrs[i] + 2 >= self.T) or (self.step_counts[i] + 1 >= self.episode_length) or bool(bankrupt_flags[i])
            done_flags.append(done)
            if done:
                self.ptrs[i] = self._sample_start()
                self.step_counts[i] = 0
                self.w_prev[i] = self.base_w[i]
                self.q_prev[i] = torch.zeros(self.N, device=self.device)
                self.W_prev[i] = 1.0
                self.cash_age_prev[i] = 0.0
                self.turn_prev[i] = 0.0
                self.cost_ante_prev[i] = 0.0
                self.cost_post_prev[i] = 0.0
            else:
                self.ptrs[i] += 1
                self.step_counts[i] += 1
                self.w_prev[i] = w_exec[i].detach()
                self.q_prev[i] = q[i].detach()
                self.W_prev[i] = W[i].detach()
                self.cash_age_prev[i] = cash_age[i].detach()
                self.turn_prev[i] = turnover[i].detach()
                self.cost_ante_prev[i] = c_ante[i].detach()
                self.cost_post_prev[i] = c_post[i].detach()
        
        done_tensor = torch.tensor(done_flags, device=self.device, dtype=torch.float32).unsqueeze(-1)
        self.state = self._gather_state(done_tensor)
        info = {
            "log_term": log_term,
            "log_gross": log_gross,
            "gross": gross,
            "bankrupt": bankrupt.float(),
            "cost_total_rate": c_tot,
            "pen_cash": pen_cash,
            "cash_age": cash_age,
            "turnover": turnover,
            "dq": dq,
            "c_post": c_post,
        }
        return self.state, reward, info


# -----------------------------------------------------------------------------
# Model components
# -----------------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: Iterable[int], out_dim: int):
        super().__init__()
        layers: List[nn.Module] = []
        last = in_dim
        for h in hidden:
            layers.append(nn.Linear(last, h))
            layers.append(nn.ReLU())
            last = h
        layers.append(nn.Linear(last, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PositionalEmbedding(nn.Module):
    def __init__(self, max_len: int, dim: int):
        super().__init__()
        self.embed = nn.Embedding(max_len, dim)

    def forward(self, n_tokens: int) -> torch.Tensor:
        idx = torch.arange(n_tokens, device=self.embed.weight.device)
        return self.embed(idx)[None, :, :]


class PatchTST(nn.Module):
    def __init__(self, D_MODEL: int, PATCH_LEN: int, N_HEADS: int, N_LAYERS: int):
        super().__init__()
        self.patch_len = PATCH_LEN
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEADS, dim_feedforward=4 * D_MODEL, dropout=0.0, batch_first=True
        )
        self.enc = nn.TransformerEncoder(encoder_layer, num_layers=N_LAYERS)
        # Infer input feature dim on first forward: proj maps (PATCH_LEN * F) -> D_MODEL
        self.proj = nn.LazyLinear(D_MODEL)
        self.pos = PositionalEmbedding(max_len=512, dim=D_MODEL)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, F]
        B, L, F = x.shape
        n_patches = L // self.patch_len
        x = x[:, : n_patches * self.patch_len, :]
        patches = x.view(B, n_patches, self.patch_len, F)
        patches = patches.reshape(B, n_patches, self.patch_len * F)
        tok = self.proj(patches) + self.pos(n_patches)
        y = self.enc(tok)
        return y.mean(dim=1)


class ActorCritic(nn.Module):
    def __init__(self, H: int, D: int, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.pi = MLP(H, hidden=[256, 256], out_dim=2 * D)
        self.v = MLP(H, hidden=[256, 256], out_dim=1)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.pi(h)
        mu_a, log_sigma_a = out.chunk(2, dim=-1)
        sigma_a = torch.clamp(torch.exp(log_sigma_a), self.cfg.sigma_min, self.cfg.sigma_max)
        v = self.v(h)
        return mu_a, sigma_a, v

    def sample(self, mu_a: torch.Tensor, sigma_a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eps = torch.randn_like(mu_a)
        a = mu_a + sigma_a * eps
        logp = gaussian_logprob(a, mu_a, sigma_a)
        ent = gaussian_entropy(sigma_a).sum(-1, keepdim=True)
        return a, logp, ent


# -----------------------------------------------------------------------------
# PPO utils
# -----------------------------------------------------------------------------

def knobs_to_weights(
    a: torch.Tensor,
    S_MAX: float,
    s_min_frac: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map unconstrained action 'a' to executable portfolio weights.

    a = [z_p (N), z_n (N), u_s (1), u_c (1)]
      p = softmax(z_p)           (long-side distribution)
      n = softmax(z_n)           (short-side distribution)
      c = sigmoid(u_c)           (cash weight in [0,1])
      s = s_min + (S_MAX-s_min)*sigmoid(u_s)  (short intensity in [s_min, S_MAX])

    Returns: (w_exec, c, s, tilde_w, p, n)
    """
    B, D = a.shape
    N = (D - 2) // 2
    z_p = a[:, :N]
    z_n = a[:, N:2 * N]
    u_s = a[:, 2 * N:2 * N + 1]
    u_c = a[:, 2 * N + 1:2 * N + 2]

    p = torch.softmax(z_p, dim=-1)
    n = torch.softmax(z_n, dim=-1)
    c = torch.sigmoid(u_c)

    # hard lower bound on s (fraction of S_MAX)
    s_min_frac = float(max(0.0, min(1.0, s_min_frac)))
    S_MAX_f = float(max(0.0, S_MAX))
    s_min = s_min_frac * S_MAX_f
    s = s_min + (S_MAX_f - s_min) * torch.sigmoid(u_s)

    tilde_w = (1.0 + s) * p - s * n
    w_risk = (1.0 - c) * tilde_w
    w0 = c
    w_exec = torch.cat([w0, w_risk], dim=-1)
    return w_exec, c, s, tilde_w, p, n


def compute_costs_from_weights(w_exec: torch.Tensor, q_prev: torch.Tensor, prices: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    w_risk = w_exec[:, 1:]
    A_nom = V_NOM * w_risk
    q_star = A_nom / (prices + EPS)
    q = round_to_step(q_star, DQ_STEP)
    dq = q - q_prev

    C_cat_ante = K_CAT * dq.abs()
    C_taf_ante = torch.where(dq < 0, K_TAF * dq.abs(), torch.zeros_like(dq))
    c_ante = (C_cat_ante + C_taf_ante) / V_NOM

    C_cat_post = ceil_cent(K_CAT * dq.abs())
    cap_tensor = torch.full_like(dq, TAF_CAP)
    C_taf_post_raw = ceil_cent(K_TAF * dq.abs())
    C_taf_post = torch.where(dq < 0, torch.minimum(cap_tensor, C_taf_post_raw), torch.zeros_like(dq))
    C_post = C_cat_post + C_taf_post
    c_post = C_post / V_NOM
    c_tot = torch.sum(C_post, dim=-1, keepdim=True) / V_NOM
    return q, dq, c_post, c_ante, c_tot


class RolloutBuffer:
    def __init__(self):
        self.data: Dict[str, List[torch.Tensor]] = {}

    def add(self, entry: Dict[str, torch.Tensor]) -> None:
        for k, v in entry.items():
            self.data.setdefault(k, []).append(v)

    def stacked(self, key: str) -> torch.Tensor:
        return torch.stack(self.data[key], dim=0)

    def compute_gae(self, gamma: float, lam: float, v_boot: torch.Tensor) -> None:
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
    # x: [B, L, F_flat]
    x = featurize_all_assets(state.mkt_window)
    # z: [B, internal_dim]
    z = torch.cat([
        state.w_prev[:, 1:],
        state.w_prev[:, :1],
        torch.log(state.W_prev + EPS),
        state.cash_age_prev,
        state.turn_prev,
        state.cost_ante_prev,
        state.cost_post_prev,
    ], dim=-1)
    return x, z


def build_h_from_xz(x: torch.Tensor, z: torch.Tensor, patchtst: PatchTST) -> torch.Tensor:
    e = patchtst(x)
    return torch.cat([e, z], dim=-1)


def build_ht(state: EnvState, patchtst: PatchTST) -> torch.Tensor:
    x, z = build_xz(state)
    return build_h_from_xz(x, z, patchtst)


@torch.no_grad()
def collect_rollout(
    env: VectorizedPortfolioEnv,
    policy: ActorCritic,
    patchtst: PatchTST,
    cfg: Config,
    lam_short: float = 0.0,
    track_weights: bool = False,
):
    buffer = RolloutBuffer()
    weights_log = []
    state = env.state

    S_MAX = (cfg.l_max - 1.0) / 2.0

    for _ in range(cfg.rollout_len):
        x, z = build_xz(state)
        h = build_h_from_xz(x, z, patchtst)

        mu_a, sigma_a, v = policy(h)
        a, logp, ent = policy.sample(mu_a, sigma_a)

        w_exec, c, s, tilde_w, p, n = knobs_to_weights(
            a,
            S_MAX=S_MAX,
            s_min_frac=cfg.s_min_frac,
        )
        next_state, r_env, info = env.step(w_exec)

        # realized short exposure and soft constraint (adaptive Lagrange multiplier)
        w_risk = w_exec[:, 1:]
        S_real = torch.relu(-w_risk).sum(dim=-1, keepdim=True)
        S_target = cfg.short_target_frac * (1.0 - c)
        g_short = S_target - S_real  # should be <= 0
        pen_short = float(lam_short) * torch.relu(g_short)

        # lightweight separation regularizer: discourage overlap between p and n
        overlap = torch.sum(p * n, dim=-1, keepdim=True)
        pen_sep = cfg.sep_coef * overlap

        r = r_env - pen_short - pen_sep

        if track_weights:
            weights_log.append(w_exec.mean(dim=0).detach().cpu().numpy())

        buffer.add({
            "x": x.detach(),
            "z": z.detach(),
            "a": a.detach(),
            "logp": logp.detach(),
            "v": v.detach(),
            "r": r.detach(),
            "r_env": r_env.detach(),
            "pen_short": pen_short.detach(),
            "pen_sep": pen_sep.detach(),
            "S_real": S_real.detach(),
            "S_target": S_target.detach(),
            "g_short": g_short.detach(),
            "overlap": overlap.detach(),
            "s": s.detach(),
            "c": c.detach(),
            "done": next_state.done.detach(),
            "log_term": info["log_term"].detach(),
            "cost_total_rate": info["cost_total_rate"].detach(),
            "pen_cash": info["pen_cash"].detach(),
            "cash_age": info["cash_age"].detach(),
            "turnover": info["turnover"].detach(),
            "sigma_a": sigma_a.detach(),
        })
        state = next_state

    # bootstrap V(s_T)
    xT, zT = build_xz(state)
    hT = build_h_from_xz(xT, zT, patchtst)
    _, _, vT = policy(hT)
    buffer.compute_gae(cfg.gamma, cfg.gae_lambda, vT.detach())

    env.state = state
    return buffer, weights_log


def ppo_update(
    policy: ActorCritic,
    patchtst: PatchTST,
    opt: torch.optim.Optimizer,
    buf: RolloutBuffer,
    cfg: Config,
) -> Dict[str, float]:
    loss_pi_total = 0.0
    loss_v_total = 0.0
    n_batches = 0

    policy.train()
    patchtst.train()

    for _ in range(cfg.ppo_epochs):
        for mb in buf.iter_minibatches(cfg.minibatch_size):
            x = mb["x"]
            z = mb["z"]
            a = mb["a"]
            old_logp = mb["logp"]
            adv = mb["adv"]
            ret = mb["ret"]

            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            h = build_h_from_xz(x, z, patchtst)
            mu_a, sigma_a, v = policy(h)

            logp = gaussian_logprob(a, mu_a, sigma_a)
            ratio = torch.exp(logp - old_logp)

            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv
            loss_pi = -torch.min(surr1, surr2).mean()

            ent = gaussian_entropy(sigma_a).sum(-1, keepdim=True)
            loss_pi = loss_pi - cfg.ent_coef * ent.mean()

            loss_v = cfg.vf_coef * ((v - ret) ** 2).mean()

            loss = loss_pi + loss_v

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(policy.parameters()) + list(patchtst.parameters()), 1.0)
            opt.step()

            loss_pi_total += float(loss_pi.detach().cpu())
            loss_v_total += float(loss_v.detach().cpu())
            n_batches += 1

    n_batches = max(n_batches, 1)
    return {
        "loss_pi": loss_pi_total / n_batches,
        "loss_v": loss_v_total / n_batches,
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


# -----------------------------------------------------------------------------
# Visualization helpers (from Visualization.py pseudocode)
# -----------------------------------------------------------------------------

class RunReader:
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir

    def read_scalars(self) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        # Use pandas for plotting compatibility
        df = pd.read_csv(self.run_dir / "logs.csv")
        series = {}
        steps = df["iter"].to_numpy()
        for col in df.columns:
            if col == "iter":
                continue
            series[col] = (steps, df[col].to_numpy())
        return series

    def read_arrays(self, name: str):
        path = self.run_dir / f"arrays/{name}.npy"
        return np.load(path)


class Viz:
    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        out_dir.mkdir(parents=True, exist_ok=True)

    def plot_series(self, series_dict: Dict[str, Tuple[np.ndarray, np.ndarray]], keys: List[str], title: str, fname: str):
        fig, ax = plt.subplots(figsize=(6, 4))
        for k in keys:
            if k not in series_dict:
                continue
            steps, vals = series_dict[k]
            ax.plot(steps, vals, label=k)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(self.out_dir / fname)
        plt.close(fig)

    def plot_hist(self, data: np.ndarray, title: str, fname: str, bins: int = 50):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(data, bins=bins)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(self.out_dir / fname)
        plt.close(fig)

    def plot_heatmap(self, M: np.ndarray, title: str, fname: str):
        fig, ax = plt.subplots(figsize=(6, 4))
        im = ax.imshow(M, aspect="auto")
        ax.set_title(title)
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(self.out_dir / fname)
        plt.close(fig)


def summarize_collapse(series: Dict[str, Tuple[np.ndarray, np.ndarray]], cfg: Config) -> Dict[str, float]:
    s = {}
    def frac(vals, cond):
        return float(np.mean(cond)) if len(vals) else 0.0

    sigma_vals = series.get("sigma_stat", (None, np.array([])))[1]
    turn_vals = series.get("turnover_mean", (None, np.array([])))[1]
    cost_vals = series.get("cost_total_rate_mean", (None, np.array([])))[1]
    cash_vals = series.get("pen_cash_mean", (None, np.array([])))[1]
    log_vals = np.abs(series.get("log_term_mean", (None, np.array([])))[1]) + EPS

    s["sigma_min_frac"] = frac(sigma_vals, sigma_vals <= cfg.sigma_min + 1e-3)
    s["turn_zero_frac"] = frac(turn_vals, turn_vals <= 1e-4)
    s["cost_dom_frac"] = frac(cost_vals, cost_vals >= 1.5 * log_vals)
    s["cash_dom_frac"] = frac(cash_vals, cash_vals >= 1.5 * log_vals)
    return s


def compute_eval_metrics(df: pd.DataFrame, ann: float = 252.0) -> Dict[str, float]:
    wealth = df["wealth"].astype(float).to_numpy() if "wealth" in df.columns else np.array([], dtype=np.float64)
    if wealth.size >= 2:
        ret = wealth[1:] / (wealth[:-1] + EPS_WEALTH) - 1.0
    else:
        ret = np.array([], dtype=np.float64)

    peak = np.maximum.accumulate(wealth) if wealth.size else np.array([], dtype=np.float64)
    dd = (wealth / (peak + EPS_WEALTH) - 1.0) if wealth.size else np.array([], dtype=np.float64)
    mdd = float(dd.min()) if dd.size else 0.0

    n = float(ret.size)
    total_return = float(wealth[-1] / (wealth[0] + EPS_WEALTH) - 1.0) if wealth.size else 0.0
    cagr = float((wealth[-1] / (wealth[0] + EPS_WEALTH)) ** (ann / max(n, 1.0)) - 1.0) if wealth.size >= 2 else 0.0

    mu = float(ret.mean()) if ret.size else 0.0
    sig = float(ret.std(ddof=0)) if ret.size else 0.0
    ann_vol = float(sig * math.sqrt(ann)) if ret.size else 0.0
    sharpe = float((mu / (sig + 1e-12)) * math.sqrt(ann)) if ret.size else 0.0

    downside = ret[ret < 0.0]
    dstd = float(downside.std(ddof=0)) if downside.size else 0.0
    sortino = float((mu / (dstd + 1e-12)) * math.sqrt(ann)) if ret.size else 0.0

    calmar = float(cagr / abs(mdd)) if mdd < 0 else float("nan")
    win_rate = float((ret > 0.0).mean()) if ret.size else 0.0

    if dd.size:
        under = dd < 0.0
        max_dur = 0
        cur = 0
        for u in under:
            if u:
                cur += 1
                if cur > max_dur:
                    max_dur = cur
            else:
                cur = 0
        max_dd_duration = int(max_dur)
    else:
        max_dd_duration = 0

    return {
        "total_return": total_return,
        "cagr": cagr,
        "annual_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": mdd,
        "calmar": calmar,
        "win_rate": win_rate,
        "max_drawdown_duration_days": max_dd_duration,
        "n_days": int(n),
    }


@torch.no_grad()
def run_equal_weight_backtest(
    cfg: Config,
    prices: np.ndarray,
    returns: np.ndarray,
    timestamps: pd.Series,
    win_len: int,
    out_dir: Path,
    device: torch.device,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_assets = prices.shape[1]
    T = prices.shape[0]

    w_exec = torch.zeros(1, n_assets + 1, device=device)
    w_exec[:, 1:] = 1.0 / n_assets
    w_prev = torch.zeros_like(w_exec)
    w_prev[:, 0] = 1.0
    q_prev = torch.zeros(1, n_assets, device=device)
    W_prev = torch.ones(1, 1, device=device)
    cash_age_prev = torch.zeros(1, 1, device=device)
    turn_prev = torch.zeros(1, 1, device=device)
    cost_ante_prev = torch.zeros(1, n_assets, device=device)
    cost_post_prev = torch.zeros(1, n_assets, device=device)

    logs = []
    weight_list = []

    for t in range(win_len, T - 1):
        r_next = torch.tensor(returns[t + 1], device=device).unsqueeze(0)
        price_t = torch.tensor(prices[t], device=device).unsqueeze(0)

        w_exec_risk = w_exec[:, 1:]
        g = torch.sum(w_exec_risk * r_next, dim=-1, keepdim=True)
        gross = 1.0 + g

        q, dq, c_post, c_ante, c_tot = compute_costs_from_weights(w_exec, q_prev, price_t)

        W_next_raw = W_prev * gross - c_tot
        bankrupt = W_next_raw <= EPS_WEALTH

        W_next_clamped = torch.clamp(W_next_raw, min=EPS_WEALTH)
        log_term = torch.log(W_next_clamped) - torch.log(W_prev + EPS_WEALTH)
        w0 = w_exec[:, :1]
        cash_holding = (w0 >= cfg.cash_tau).float()
        cash_age = cash_holding * (cash_age_prev + 1.0)
        pen_cash = cfg.lambda_cash * w0 * cash_age

        reward = log_term - pen_cash
        turnover = torch.sum(torch.abs(w_exec - w_prev), dim=-1, keepdim=True)

        W_next = torch.where(bankrupt, torch.zeros_like(W_next_raw), W_next_raw)
        W_prev = W_next
        weight_list.append(w_exec.squeeze(0).cpu().numpy())
        logs.append({
            "timestamp": timestamps.iloc[t],
            "wealth": W_prev.item(),
            "reward": reward.item(),
            "log_term": log_term.item(),
            "gross": gross.item(),
            "bankrupt": bool(bankrupt.item()),
            "cost_total_rate": c_tot.item(),
            "pen_cash": pen_cash.item(),
            "turnover": turnover.item(),
            "w0": w0.item(),
        })

        if bool(bankrupt.item()):
            break

        w_prev = w_exec.detach()
        q_prev = q.detach()
        cash_age_prev = cash_age.detach()
        turn_prev = turnover.detach()
        cost_ante_prev = c_ante.detach()
        cost_post_prev = c_post.detach()

    df = pd.DataFrame(logs)
    if weight_list:
        W_arr = np.stack(weight_list, axis=0)
        for i in range(W_arr.shape[1]):
            df[f"w{i}"] = W_arr[:, i]
        np.save(out_dir / "eval_weights.npy", W_arr)
    df.to_csv(out_dir / "eval.csv", index=False)

    metrics = compute_eval_metrics(df, ann=252.0)
    (out_dir / "eval_metrics.json").write_text(json.dumps(metrics, indent=2))

def make_report(run_dir: Path, out_dir: Path, cfg: Config) -> None:
    rr = RunReader(run_dir)
    scalars = rr.read_scalars()
    viz = Viz(out_dir)

    viz.plot_series(
        scalars,
        keys=["reward_mean", "log_term_mean", "cost_total_rate_mean", "pen_cash_mean"],
        title="Reward decomposition",
        fname="train_reward_decomp.png",
    )
    viz.plot_series(
        scalars,
        keys=["turnover_mean"],
        title="Turnover",
        fname="train_turnover.png",
    )
    viz.plot_series(
        scalars,
        keys=["sigma_stat"],
        title="Exploration / Policy std (sigma)",
        fname="train_sigma.png",
    )

    viz.plot_series(
        scalars,
        keys=["S_real_mean", "S_target_mean", "short_lambda"],
        title="Short constraint (S_real vs target)",
        fname="train_short_constraint.png",
    )
    viz.plot_series(
        scalars,
        keys=["overlap_mean"],
        title="p/n overlap",
        fname="train_pn_overlap.png",
    )

    collapse = summarize_collapse(scalars, cfg)
    (out_dir / "collapse_summary.json").write_text(json.dumps(collapse, indent=2))


# -----------------------------------------------------------------------------
# Training loop
# -----------------------------------------------------------------------------

def train(cfg: Config) -> None:
    device = torch.device(cfg.device)
    set_seed(cfg.seed)

    prices, returns = load_market_data(cfg.data_path)
    features = build_feature_tensor(prices, returns)
    n_assets = prices.shape[1]

    env = VectorizedPortfolioEnv(prices, features, returns, cfg, device)
    patchtst = PatchTST(D_MODEL=cfg.d_model, PATCH_LEN=cfg.patch_len, N_HEADS=cfg.n_heads, N_LAYERS=cfg.n_layers).to(device)

    internal_dim = 3 * n_assets + 4
    H = cfg.d_model + internal_dim
    D = 2 * n_assets + 2
    policy = ActorCritic(H=H, D=D, cfg=cfg).to(device)

    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    logs: List[Dict[str, float]] = []

    env.reset()
    # Materialize LazyLinear params before creating optimizer
    with torch.no_grad():
        x0 = featurize_all_assets(env.state.mkt_window)
        _ = patchtst(x0)

    opt = torch.optim.Adam(list(policy.parameters()) + list(patchtst.parameters()), lr=cfg.lr)

    stopper = None  # disable early stop for longer training
    lam_short = cfg.short_lambda_init

    for iter_k in range(cfg.max_iters):
        track_w = cfg.log_weights_every > 0 and (iter_k % cfg.log_weights_every == 0)
        buf, w_log = collect_rollout(env, policy, patchtst, cfg, lam_short=lam_short, track_weights=track_w)
        # dual ascent on short constraint: g = S_target - S_real <= 0
        g_mean = (buf.mean("S_target") - buf.mean("S_real")).item()
        lam_short = float(np.clip(lam_short + cfg.short_lambda_lr * g_mean, 0.0, cfg.short_lambda_max))

        log = {
            "iter": iter_k,
            "reward_mean": buf.mean("r").item(),
            "log_term_mean": buf.mean("log_term").item(),
            "cost_total_rate_mean": buf.mean("cost_total_rate").item(),
            "pen_cash_mean": buf.mean("pen_cash").item(),
            "turnover_mean": buf.mean("turnover").item(),
            "sigma_stat": buf.median("sigma_a").item(),
            "reward_env_mean": buf.mean("r_env").item(),
            "pen_short_mean": buf.mean("pen_short").item(),
            "pen_sep_mean": buf.mean("pen_sep").item(),
            "S_real_mean": buf.mean("S_real").item(),
            "S_target_mean": buf.mean("S_target").item(),
            "g_short_mean": buf.mean("g_short").item(),
            "overlap_mean": buf.mean("overlap").item(),
            "s_mean": buf.mean("s").item(),
            "c_mean": buf.mean("c").item(),
            "short_lambda": lam_short,
            "short_g_mean": g_mean,
        }

        losses = ppo_update(policy, patchtst, opt, buf, cfg)
        log.update(losses)

        logs.append(log)
        pl.DataFrame(logs).write_csv(cfg.run_dir / "logs.csv")

        # simple console progress
        msg = f"[iter {iter_k}] reward={log['reward_mean']:.4f} env={log['reward_env_mean']:.4f} shortλ={log['short_lambda']:.3f} S_real={log['S_real_mean']:.4f}/{log['S_target_mean']:.4f} cost={log['cost_total_rate_mean']:.6f} turnover={log['turnover_mean']:.4f} sigma_med={log['sigma_stat']:.4f}"
        if track_w and w_log:
            w_arr = np.stack(w_log, axis=0)
            w_mean = w_arr.mean(axis=0)
            msg += f" | w_mean_first3={w_mean[:3]}"
            np.save(cfg.run_dir / f"weights_iter_{iter_k}.npy", w_arr)
        print(msg)

        if stopper:
            if stopper.update(log):
                break

    # save checkpoint
    ckpt = {
        "policy": policy.state_dict(),
        "patchtst": patchtst.state_dict(),
        "cfg": cfg.__dict__,
    }
    torch.save(ckpt, cfg.run_dir / "checkpoint.pt")

    make_report(cfg.run_dir, cfg.run_dir / "plots", cfg)

    # Auto backtest after training (sequential, full dataset) + extra eval plots
    run_backtest(cfg, ckpt_path=cfg.run_dir / "checkpoint.pt")


# ----------------------------------------------------------------------------- 
# Backtest (sequential, full dataset, no resampling)
# -----------------------------------------------------------------------------

@torch.no_grad()
def run_backtest(cfg: Config, ckpt_path: Path | None = None) -> None:
    device = torch.device(cfg.device)
    # load checkpoint (defaults to run_dir/checkpoint.pt)
    ckpt_file = ckpt_path or (cfg.run_dir / "checkpoint.pt")
    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
    saved_cfg = ckpt.get("cfg", cfg.__dict__)

    prices, returns = load_market_data(cfg.data_path)
    features = build_feature_tensor(prices, returns)
    n_assets = prices.shape[1]

    # rebuild models using saved hyperparams where available
    d_model = saved_cfg.get("d_model", cfg.d_model)
    patch_len = saved_cfg.get("patch_len", cfg.patch_len)
    n_heads = saved_cfg.get("n_heads", cfg.n_heads)
    n_layers = saved_cfg.get("n_layers", cfg.n_layers)
    l_max = saved_cfg.get("l_max", cfg.l_max)
    S_MAX = (l_max - 1.0) / 2.0
    # ensure eval uses the same cash penalty settings as training (if saved)
    cfg.cash_tau = saved_cfg.get("cash_tau", cfg.cash_tau)
    cfg.lambda_cash = saved_cfg.get("lambda_cash", cfg.lambda_cash)
    s_min_frac = saved_cfg.get("s_min_frac", getattr(cfg, "s_min_frac", 0.0))

    patchtst = PatchTST(D_MODEL=d_model, PATCH_LEN=patch_len, N_HEADS=n_heads, N_LAYERS=n_layers).to(device)
    patchtst.load_state_dict(ckpt["patchtst"])

    internal_dim = 3 * n_assets + 4
    H = d_model + internal_dim
    D = 2 * n_assets + 2
    policy = ActorCritic(H=H, D=D, cfg=cfg).to(device)
    policy.load_state_dict(ckpt["policy"])

    patchtst.eval()
    policy.eval()

    # initial state
    T = prices.shape[0]
    win_len = saved_cfg.get("win_len", cfg.win_len)
    w_prev = torch.zeros(1, n_assets + 1, device=device)
    w_prev[:, 0] = 1.0
    q_prev = torch.zeros(1, n_assets, device=device)
    W_prev = torch.ones(1, 1, device=device)
    cash_age_prev = torch.zeros(1, 1, device=device)
    turn_prev = torch.zeros(1, 1, device=device)
    cost_ante_prev = torch.zeros(1, n_assets, device=device)
    cost_post_prev = torch.zeros(1, n_assets, device=device)

    logs = []
    weight_list = []
    timestamps = pd.read_csv(cfg.data_path)["timestamp"]

    for t in range(win_len, T - 1):
        mkt_window = torch.tensor(features[t - win_len : t], device=device).unsqueeze(0)  # [1,L,N,F]
        state_dummy = type("S", (), {})()
        state_dummy.mkt_window = mkt_window
        state_dummy.w_prev = w_prev
        state_dummy.W_prev = W_prev
        state_dummy.cash_age_prev = cash_age_prev
        state_dummy.turn_prev = turn_prev
        state_dummy.cost_ante_prev = cost_ante_prev
        state_dummy.cost_post_prev = cost_post_prev

        x = featurize_all_assets(state_dummy.mkt_window)
        e = patchtst(x)
        z = torch.cat([
            state_dummy.w_prev[:, 1:],
            state_dummy.w_prev[:, :1],
            torch.log(state_dummy.W_prev + EPS),
            state_dummy.cash_age_prev,
            state_dummy.turn_prev,
            state_dummy.cost_ante_prev,
            state_dummy.cost_post_prev,
        ], dim=-1)
        h = torch.cat([e, z], dim=-1)

        mu_a, sigma_a, v = policy(h)
        a = mu_a  # deterministic mean action
        w_exec, c, s, tilde_w, p, n = knobs_to_weights(a, S_MAX=S_MAX, s_min_frac=s_min_frac)

        r_next = torch.tensor(returns[t + 1], device=device).unsqueeze(0)
        price_t = torch.tensor(prices[t], device=device).unsqueeze(0)

        w_exec_risk = w_exec[:, 1:]
        S_real = torch.relu(-w_exec_risk).sum(dim=-1, keepdim=True)
        S_target = cfg.short_target_frac * (1.0 - c)
        overlap = torch.sum(p * n, dim=-1, keepdim=True)
        g = torch.sum(w_exec_risk * r_next, dim=-1, keepdim=True)
        gross = 1.0 + g

        q, dq, c_post, c_ante, c_tot = compute_costs_from_weights(w_exec, q_prev, price_t)

        W_next_raw = W_prev * gross - c_tot
        bankrupt = W_next_raw <= EPS_WEALTH

        W_next_clamped = torch.clamp(W_next_raw, min=EPS_WEALTH)
        log_term = torch.log(W_next_clamped) - torch.log(W_prev + EPS_WEALTH)
        log_gross = torch.log(torch.clamp(gross, min=EPS_GROSS))

        w0 = w_exec[:, :1]
        cash_holding = (w0 >= cfg.cash_tau).float()
        cash_age = cash_holding * (cash_age_prev + 1.0)
        pen_cash = cfg.lambda_cash * w0 * cash_age

        reward = log_term - pen_cash
        turnover = torch.sum(torch.abs(w_exec - w_prev), dim=-1, keepdim=True)

        W_next = torch.where(bankrupt, torch.zeros_like(W_next_raw), W_next_raw)
        W_prev = W_next
        weight_list.append(w_exec.squeeze(0).cpu().numpy())
        logs.append({
            "timestamp": timestamps.iloc[t],
            "wealth": W_prev.item(),
            "reward": reward.item(),
            "log_term": log_term.item(),
            "gross": gross.item(),
            "bankrupt": bool(bankrupt.item()),
            "cost_total_rate": c_tot.item(),
            "pen_cash": pen_cash.item(),
            "turnover": turnover.item(),
            "w0": w0.item(),
            "s": s.item(),
            "S_real": S_real.item(),
            "S_target": S_target.item(),
            "overlap": overlap.item(),
        })

        if bool(bankrupt.item()):
            break

        # update state
        w_prev = w_exec.detach()
        q_prev = q.detach()
        cash_age_prev = cash_age.detach()
        turn_prev = turnover.detach()
        cost_ante_prev = c_ante.detach()
        cost_post_prev = c_post.detach()

    df = pd.DataFrame(logs)
    if weight_list:
        W_arr = np.stack(weight_list, axis=0)
        for i in range(W_arr.shape[1]):
            df[f"w{i}"] = W_arr[:, i]
        np.save(cfg.run_dir / "eval_weights.npy", W_arr)
    df.to_csv(cfg.run_dir / "eval.csv", index=False)

    # backtest metrics (daily frequency)
    eval_dir = cfg.run_dir / "eval_plots"
    eval_dir.mkdir(parents=True, exist_ok=True)
    metrics = compute_eval_metrics(df, ann=252.0)
    (eval_dir / "eval_metrics.json").write_text(json.dumps(metrics, indent=2))

    equal_dir = cfg.run_dir / "equal_weight"
    run_equal_weight_backtest(cfg, prices, returns, timestamps, win_len, equal_dir, device)


# ----------------------------------------------------------------------------- 
# CLI
# ----------------------------------------------------------------------------- 

def parse_args(argv: List[str] | None = None) -> Tuple[Config, bool, Path | None]:
    parser = argparse.ArgumentParser(description="PatchTST-PPO demo", allow_abbrev=False)
    parser.add_argument("--data-path", type=Path, default=Config.data_path)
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
    # portfolio mapping / short controls
    parser.add_argument("--l-max", type=float, default=Config.l_max)
    parser.add_argument("--cash-tau", type=float, default=Config.cash_tau)
    parser.add_argument("--lambda-cash", type=float, default=Config.lambda_cash)
    parser.add_argument("--s-min-frac", type=float, default=Config.s_min_frac)
    parser.add_argument("--short-target-frac", type=float, default=Config.short_target_frac)
    parser.add_argument("--short-lambda-init", type=float, default=Config.short_lambda_init)
    parser.add_argument("--short-lambda-lr", type=float, default=Config.short_lambda_lr)
    parser.add_argument("--short-lambda-max", type=float, default=Config.short_lambda_max)
    parser.add_argument("--sep-coef", type=float, default=Config.sep_coef)
    parser.add_argument("--backtest", action="store_true", help="Run backtest using saved checkpoint")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint path (defaults to run_dir/checkpoint.pt)")
    args, _ = parser.parse_known_args(argv)

    cfg = Config(
        data_path=args.data_path,
        feature_spec_path=args.feature_spec,
        run_dir=args.run_dir,
        seed=args.seed,
        max_iters=args.max_iters,
        rollout_len=args.rollout_len,
        batch_envs=args.batch_envs,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
        device=args.device,
        episode_length=args.episode_length,
        l_max=args.l_max,
        cash_tau=args.cash_tau,
        lambda_cash=args.lambda_cash,
        s_min_frac=args.s_min_frac,
        short_target_frac=args.short_target_frac,
        short_lambda_init=args.short_lambda_init,
        short_lambda_lr=args.short_lambda_lr,
        short_lambda_max=args.short_lambda_max,
        sep_coef=args.sep_coef,
    )
    return cfg, args.backtest, args.checkpoint


def main(argv: List[str] | None = None) -> None:
    cfg, do_backtest, ckpt_path = parse_args(argv)
    if do_backtest:
        run_backtest(cfg, ckpt_path)
    else:
        train(cfg)


if __name__ == "__main__":
    main()
