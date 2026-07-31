from __future__ import annotations

"""Portfolio parameterization and execution-aware transaction-cost accounting.

PPO emits unconstrained knobs.  This module maps them to self-financing target
weights, converts targets to tradable shares, applies liquidity limits, and
returns the executed weights plus the costs charged by the environment.
"""

from dataclasses import dataclass
from typing import Tuple

import torch

from .config import DQ_STEP, EPS, K_CAT, K_TAF, TAF_CAP, V_NOM
from .utils import ceil_cent, round_to_step


def apply_selection_bias_to_action(
    a: torch.Tensor,
    selection_scores: torch.Tensor | None = None,
    selection_bias_scale: float = 0.0,
) -> torch.Tensor:
    """Tilt long/short logits with an external scorer without changing controls."""
    if selection_scores is None or float(selection_bias_scale) == 0.0:
        return a

    B, D = a.shape
    N = (D - 2) // 2
    if selection_scores.shape != (B, N):
        raise ValueError(f"selection_scores shape {selection_scores.shape} does not match action shape {a.shape}.")

    a_adj = a.clone()
    bias = float(selection_bias_scale) * selection_scores
    a_adj[:, :N] = a_adj[:, :N] + bias
    a_adj[:, N:2 * N] = a_adj[:, N:2 * N] - bias
    return a_adj


def knobs_to_weights(
    a: torch.Tensor,
    S_MAX: float,
    s_min_frac: float = 0.0,
    selection_scores: torch.Tensor | None = None,
    selection_bias_scale: float = 0.0,
    selection_topk: int = 0,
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
    # Split one action vector into long scores, short scores, short-intensity control, and cash control.
    z_p = a[:, :N]
    z_n = a[:, N:2 * N]
    u_s = a[:, 2 * N:2 * N + 1]
    u_c = a[:, 2 * N + 1:2 * N + 2]

    if selection_scores is not None:
        if selection_scores.shape != z_p.shape:
            raise ValueError(f"selection_scores shape {selection_scores.shape} does not match logits {z_p.shape}.")
        bias = float(selection_bias_scale) * selection_scores
        z_p = z_p + bias
        z_n = z_n - bias
        topk = int(selection_topk)
        if 0 < topk < N:
            keep_idx = torch.topk(selection_scores, k=topk, dim=-1).indices
            keep_mask = torch.zeros_like(z_p, dtype=torch.bool)
            keep_mask.scatter_(1, keep_idx, True)
            z_p = torch.where(keep_mask, z_p, torch.full_like(z_p, -1e9))

    # Softmax distributions keep each long and short sleeve internally normalized.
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


@dataclass
class ExecutionCosts:
    """Executed shares, realized weights, and all fee/liquidity diagnostics."""
    w_exec: torch.Tensor
    q: torch.Tensor
    dq: torch.Tensor
    c_post: torch.Tensor
    c_ante: torch.Tensor
    c_impact: torch.Tensor
    c_tot: torch.Tensor
    liquidity_clip_fraction: torch.Tensor
    liquidity_max_participation: torch.Tensor


def portfolio_weights_from_shares(
    q: torch.Tensor,
    prices: torch.Tensor,
    wealth: torch.Tensor,
) -> torch.Tensor:
    """Mark shares to current wealth and infer the residual cash allocation."""
    nominal_base = V_NOM * torch.clamp(wealth, min=EPS)
    actual_risk_w = q * prices / nominal_base
    actual_cash_w = 1.0 - actual_risk_w.sum(dim=-1, keepdim=True)
    return torch.cat([actual_cash_w, actual_risk_w], dim=-1)


def execute_weights_with_costs(
    w_exec: torch.Tensor,
    q_prev: torch.Tensor,
    prices: torch.Tensor,
    wealth: torch.Tensor | None = None,
    adv: torch.Tensor | None = None,
    impact_k: float = 0.0,
    impact_alpha: float = 1.0,
    adv_participation_limit: float = 0.0,
) -> ExecutionCosts:
    """Execute a target allocation at current prices and calculate trading costs.

    Costs are returned as rates relative to the fixed nominal convention.  The
    caller is responsible for charging ``c_tot`` exactly once in wealth space.
    """
    if wealth is None:
        wealth = torch.ones(q_prev.shape[0], 1, device=q_prev.device, dtype=q_prev.dtype)
    nominal_base = V_NOM * torch.clamp(wealth, min=EPS)
    w_risk = w_exec[:, 1:]
    A_nom = nominal_base * w_risk
    q_star = A_nom / (prices + EPS)
    # Discrete share rounding makes the executed portfolio differ from its target.
    q_target = round_to_step(q_star, DQ_STEP)
    dq_target = q_target - q_prev

    # A participation cap partially fills oversized orders instead of assuming
    # unlimited liquidity; the remaining deviation persists in actual weights.
    if adv is not None and adv_participation_limit > 0.0:
        adv_clamped = torch.clamp(adv, min=EPS)
        dq_limit = adv_clamped * float(adv_participation_limit)
        dq = torch.clamp(dq_target, min=-dq_limit, max=dq_limit)
        q = q_prev + dq
        clip_mask = torch.abs(dq_target) > torch.abs(dq) + EPS
        liquidity_clip_fraction = clip_mask.float().mean(dim=-1, keepdim=True)
        liquidity_max_participation = torch.max(torch.abs(dq) / adv_clamped, dim=-1, keepdim=True).values
    else:
        q = q_target
        dq = dq_target
        liquidity_clip_fraction = torch.zeros(q.shape[0], 1, device=q.device, dtype=q.dtype)
        liquidity_max_participation = torch.zeros(q.shape[0], 1, device=q.device, dtype=q.dtype)

    actual_w_exec = portfolio_weights_from_shares(q, prices, wealth)

    # Keep analytic (ante) and exchange-rounded (post) fee calculations separate:
    # the post value is the amount that is actually charged to portfolio wealth.
    C_cat_ante = K_CAT * dq.abs()
    C_taf_ante = torch.where(dq < 0, K_TAF * dq.abs(), torch.zeros_like(dq))
    c_ante = (C_cat_ante + C_taf_ante) / V_NOM

    C_cat_post = ceil_cent(K_CAT * dq.abs())
    cap_tensor = torch.full_like(dq, TAF_CAP)
    C_taf_post_raw = ceil_cent(K_TAF * dq.abs())
    C_taf_post = torch.where(dq < 0, torch.minimum(cap_tensor, C_taf_post_raw), torch.zeros_like(dq))
    C_post = C_cat_post + C_taf_post
    c_post = C_post / V_NOM

    if adv is None or impact_k <= 0.0:
        c_impact = torch.zeros(q.shape[0], 1, device=q.device, dtype=q.dtype)
    else:
        adv_clamped = torch.clamp(adv, min=EPS)
        traded_notional_rate = torch.abs(dq) * prices / V_NOM
        participation = torch.abs(dq) / adv_clamped
        c_impact = impact_k * traded_notional_rate * torch.pow(participation, impact_alpha)
        c_impact = torch.sum(c_impact, dim=-1, keepdim=True)

    c_tot = torch.sum(C_post, dim=-1, keepdim=True) / V_NOM + c_impact
    return ExecutionCosts(
        w_exec=actual_w_exec,
        q=q,
        dq=dq,
        c_post=c_post,
        c_ante=c_ante,
        c_impact=c_impact,
        c_tot=c_tot,
        liquidity_clip_fraction=liquidity_clip_fraction,
        liquidity_max_participation=liquidity_max_participation,
    )


def compute_costs_from_weights(
    w_exec: torch.Tensor,
    q_prev: torch.Tensor,
    prices: torch.Tensor,
    wealth: torch.Tensor | None = None,
    adv: torch.Tensor | None = None,
    impact_k: float = 0.0,
    impact_alpha: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    result = execute_weights_with_costs(
        w_exec,
        q_prev,
        prices,
        wealth,
        adv,
        impact_k,
        impact_alpha,
        adv_participation_limit=0.0,
    )
    q = result.q
    dq = result.dq
    c_post = result.c_post
    c_ante = result.c_ante
    c_impact = result.c_impact
    c_tot = result.c_tot
    return q, dq, c_post, c_ante, c_impact, c_tot
