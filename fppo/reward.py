from __future__ import annotations

"""Single-source-of-truth wealth transition and reward shaping formulas."""

from dataclasses import dataclass

import torch

from .config import Config, EPS_GROSS, EPS_WEALTH


@dataclass(frozen=True)
class RewardTerms:
    """Named accounting outputs retained for learning, evaluation, and audit logs."""
    W_next_raw: torch.Tensor
    W_next_clamped: torch.Tensor
    W_peak_next: torch.Tensor
    bankrupt: torch.Tensor
    log_term: torch.Tensor
    log_gross: torch.Tensor
    drawdown: torch.Tensor
    cash_age: torch.Tensor
    turnover_l1: torch.Tensor
    turnover_one_way: torch.Tensor
    pen_cash: torch.Tensor
    pen_dd: torch.Tensor
    pen_turnover: torch.Tensor
    reward_env: torch.Tensor


def compute_reward_terms(
    *,
    W_prev: torch.Tensor,
    W_peak_prev: torch.Tensor,
    gross: torch.Tensor,
    cost_total: torch.Tensor,
    w_exec: torch.Tensor,
    w_prev: torch.Tensor,
    cash_age_prev: torch.Tensor,
    cfg: Config,
) -> RewardTerms:
    """Compute the environment transition reward from one accounting formula.

    Transaction costs enter once through ``W_next_raw``. The reward then uses
    net log-wealth growth and subtracts only behavioral shaping penalties.
    """
    # Costs are monetary cash losses, so they are subtracted once from wealth,
    # rather than being deducted again as a separate reward component.
    W_next_raw = W_prev * gross - cost_total
    bankrupt = W_next_raw <= EPS_WEALTH
    W_next_clamped = torch.clamp(W_next_raw, min=EPS_WEALTH)
    log_term = torch.log(W_next_clamped) - torch.log(
        torch.clamp(W_prev, min=EPS_WEALTH)
    )
    log_gross = torch.log(torch.clamp(gross, min=EPS_GROSS))

    W_peak_next = torch.maximum(W_peak_prev, W_next_clamped)
    drawdown = 1.0 - W_next_clamped / torch.clamp(
        W_peak_next,
        min=EPS_WEALTH,
    )

    # Behavioral penalties shape the policy but never alter the wealth ledger.
    cash_weight = w_exec[:, :1]
    cash_holding = (cash_weight >= cfg.cash_tau).to(cash_weight.dtype)
    cash_age_cap = float(
        max(1, min(cfg.cash_age_cap, cfg.episode_length))
    )
    cash_age = cash_holding * torch.clamp(
        cash_age_prev + 1.0,
        max=cash_age_cap,
    )
    pen_cash = cfg.lambda_cash * cash_weight * cash_age
    pen_dd = cfg.lambda_dd * drawdown

    turnover_l1 = torch.sum(
        torch.abs(w_exec - w_prev),
        dim=-1,
        keepdim=True,
    )
    turnover_one_way = 0.5 * turnover_l1
    pen_turnover = cfg.lambda_turnover * turnover_l1
    reward_env = log_term - pen_cash - pen_dd - pen_turnover

    return RewardTerms(
        W_next_raw=W_next_raw,
        W_next_clamped=W_next_clamped,
        W_peak_next=W_peak_next,
        bankrupt=bankrupt,
        log_term=log_term,
        log_gross=log_gross,
        drawdown=drawdown,
        cash_age=cash_age,
        turnover_l1=turnover_l1,
        turnover_one_way=turnover_one_way,
        pen_cash=pen_cash,
        pen_dd=pen_dd,
        pen_turnover=pen_turnover,
        reward_env=reward_env,
    )
