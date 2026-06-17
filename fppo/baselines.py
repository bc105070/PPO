from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import Config, EPS_GROSS, EPS_WEALTH, V_NOM
from .portfolio import execute_weights_with_costs, portfolio_weights_from_shares
from .reporting import compute_eval_metrics


def _project_to_simplex(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return v
    if np.all(v <= 0.0):
        return np.full_like(v, 1.0 / v.size)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, v.size + 1) > (cssv - 1.0))[0]
    if rho.size == 0:
        theta = (cssv[-1] - 1.0) / float(v.size)
    else:
        rho_idx = int(rho[-1])
        theta = (cssv[rho_idx] - 1.0) / float(rho_idx + 1)
    w = np.maximum(v - theta, 0.0)
    s = w.sum()
    if not np.isfinite(s) or s <= 0.0:
        return np.full_like(v, 1.0 / v.size)
    return w / s


def _shrink_cov(window_returns: np.ndarray, ridge: float = 1e-4) -> np.ndarray:
    x = np.asarray(window_returns, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if x.shape[0] == 0:
        return ridge * np.eye(x.shape[1], dtype=np.float64)
    if x.shape[0] == 1:
        diag = np.var(x, axis=0, ddof=0) + ridge
        return np.diag(diag)
    cov = np.cov(x, rowvar=False, ddof=0)
    cov = np.atleast_2d(cov).astype(np.float64)
    diag = np.diag(np.diag(cov))
    shrink = 0.5 * cov + 0.5 * diag
    shrink += ridge * np.eye(shrink.shape[0], dtype=np.float64)
    return shrink


def _equal_weight_target(n_assets: int) -> np.ndarray:
    if n_assets <= 0:
        return np.zeros(0, dtype=np.float64)
    return np.full(n_assets, 1.0 / n_assets, dtype=np.float64)


def _buy_and_hold_weights(n_assets: int) -> np.ndarray:
    return _equal_weight_target(n_assets)


def _min_vol_weights(window_returns: np.ndarray, n_iter: int = 250) -> np.ndarray:
    n_assets = window_returns.shape[1]
    if n_assets == 0:
        return np.zeros(0, dtype=np.float64)
    if window_returns.shape[0] < 2:
        return _equal_weight_target(n_assets)
    cov = _shrink_cov(window_returns, ridge=1e-5)
    if cov.size == 0 or not np.isfinite(cov).all():
        return _equal_weight_target(n_assets)
    w = _equal_weight_target(n_assets)
    step = 1.0 / (np.max(np.diag(cov)) + 1e-6)
    for _ in range(n_iter):
        grad = cov @ w
        w_new = _project_to_simplex(w - step * grad)
        if np.linalg.norm(w_new - w, ord=1) < 1e-8:
            w = w_new
            break
        w = w_new
    if not np.isfinite(w).all() or w.sum() <= 0.0:
        return _equal_weight_target(n_assets)
    return w


def _risk_parity_weights(window_returns: np.ndarray, n_iter: int = 300) -> np.ndarray:
    n_assets = window_returns.shape[1]
    if n_assets == 0:
        return np.zeros(0, dtype=np.float64)
    if window_returns.shape[0] < 2:
        return _equal_weight_target(n_assets)
    cov = _shrink_cov(window_returns, ridge=1e-5)
    if cov.size == 0 or not np.isfinite(cov).all():
        return _equal_weight_target(n_assets)
    w = _equal_weight_target(n_assets)
    for _ in range(n_iter):
        mrc = cov @ w
        port_var = float(w @ mrc)
        if not np.isfinite(port_var) or port_var <= 0.0:
            return _equal_weight_target(n_assets)
        rc = w * mrc
        target = port_var / float(n_assets)
        update = target / (rc + 1e-12)
        w_new = np.clip(w * update, 1e-12, None)
        w_new /= w_new.sum()
        if np.linalg.norm(w_new - w, ord=1) < 1e-8:
            w = w_new
            break
        w = w_new
    if not np.isfinite(w).all() or w.sum() <= 0.0:
        return _equal_weight_target(n_assets)
    return w


def _as_weight_tensor(weights: np.ndarray, device: torch.device) -> torch.Tensor:
    w = torch.zeros(1, weights.size + 1, device=device)
    w[:, 1:] = torch.tensor(weights, device=device, dtype=torch.float32).unsqueeze(0)
    return w


def _run_rebalanced_baseline_backtest(
    cfg: Config,
    prices: np.ndarray,
    returns: np.ndarray,
    volumes: np.ndarray,
    timestamps: pd.Series,
    win_len: int,
    out_dir: Path,
    device: torch.device,
    strategy_name: str,
    weight_fn,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_assets = prices.shape[1]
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

    for t in range(win_len, T - 1):
        risk_w = weight_fn(t)
        w_exec = _as_weight_tensor(np.asarray(risk_w, dtype=np.float64), device)
        r_next = torch.tensor(returns[t + 1], device=device).unsqueeze(0)
        price_t = torch.tensor(prices[t], device=device).unsqueeze(0)
        w_prev = portfolio_weights_from_shares(q_prev, price_t, W_prev)
        adv_t = torch.tensor(volumes[t], device=device).unsqueeze(0)

        execution = execute_weights_with_costs(
            w_exec,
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
        c_post = execution.c_post
        c_ante = execution.c_ante
        c_impact = execution.c_impact
        c_tot = execution.c_tot

        w_exec_risk = w_exec[:, 1:]
        g = torch.sum(w_exec_risk * r_next, dim=-1, keepdim=True)
        gross = 1.0 + g
        c_post = cfg.cost_scale * c_post
        c_ante = cfg.cost_scale * c_ante
        c_impact = cfg.cost_scale * c_impact
        c_tot = cfg.cost_scale * c_tot

        W_next_raw = W_prev * gross - c_tot
        bankrupt = W_next_raw <= EPS_WEALTH

        W_next_clamped = torch.clamp(W_next_raw, min=EPS_WEALTH)
        log_term = torch.log(W_next_clamped) - torch.log(W_prev + EPS_WEALTH)
        W_peak_next = torch.maximum(W_peak_prev, W_next_clamped)
        drawdown = 1.0 - W_next_clamped / (W_peak_next + EPS_WEALTH)
        log_gross = torch.log(torch.clamp(gross, min=EPS_GROSS))

        w0 = w_exec[:, :1]
        cash_holding = (w0 >= cfg.cash_tau).float()
        cash_age = cash_holding * (cash_age_prev + 1.0)
        pen_cash = cfg.lambda_cash * w0 * cash_age
        pen_dd = cfg.lambda_dd * drawdown

        turnover = torch.sum(torch.abs(w_exec - w_prev), dim=-1, keepdim=True)
        pen_turnover = cfg.lambda_turnover * turnover
        reward = log_term - pen_cash - pen_dd - pen_turnover

        W_next = torch.where(bankrupt, torch.zeros_like(W_next_raw), W_next_raw)
        W_prev = W_next
        weight_list.append(w_exec.squeeze(0).cpu().numpy())
        logs.append({
            "timestamp": timestamps.iloc[t],
            "strategy": strategy_name,
            "wealth": W_prev.item(),
            "reward": reward.item(),
            "log_term": log_term.item(),
            "log_gross": log_gross.item(),
            "gross": gross.item(),
            "bankrupt": bool(bankrupt.item()),
            "cost_total_rate": c_tot.item(),
            "c_impact": c_impact.item(),
            "pen_cash": pen_cash.item(),
            "pen_dd": pen_dd.item(),
            "pen_turnover": pen_turnover.item(),
            "turnover": turnover.item(),
            "drawdown": drawdown.item(),
            "W_peak": W_peak_next.item(),
            "w0": w0.item(),
            "liquidity_clip_fraction": execution.liquidity_clip_fraction.item(),
            "liquidity_max_participation": execution.liquidity_max_participation.item(),
        })

        if bool(bankrupt.item()):
            break

        q_prev = q.detach()
        W_peak_prev = W_peak_next.detach()
        drawdown_prev = drawdown.detach()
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


@torch.no_grad()
def run_buy_and_hold_backtest(
    cfg: Config,
    prices: np.ndarray,
    returns: np.ndarray,
    volumes: np.ndarray,
    timestamps: pd.Series,
    win_len: int,
    out_dir: Path,
    device: torch.device,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_assets = prices.shape[1]
    T = prices.shape[0]

    init_risk_w = _buy_and_hold_weights(n_assets)
    init_w_exec = _as_weight_tensor(init_risk_w, device)
    price_t0 = torch.tensor(prices[win_len], device=device).unsqueeze(0)
    adv_t0 = torch.tensor(volumes[win_len], device=device).unsqueeze(0)

    execution = execute_weights_with_costs(
        init_w_exec,
        torch.zeros(1, n_assets, device=device),
        price_t0,
        torch.ones(1, 1, device=device),
        adv_t0,
        cfg.impact_k,
        cfg.impact_alpha,
        cfg.adv_participation_limit,
    )
    q_hold = execution.q
    c_impact = execution.c_impact
    c_tot = execution.c_tot
    c_impact = cfg.cost_scale * c_impact
    c_tot = cfg.cost_scale * c_tot

    initial_risky_value = torch.sum(q_hold * price_t0, dim=-1, keepdim=True) / V_NOM
    cash_rate = 1.0 - initial_risky_value
    initial_cost = c_tot
    W_prev = torch.clamp(initial_risky_value + cash_rate - initial_cost, min=EPS_WEALTH)
    W_peak_prev = W_prev.clone()
    base_cash_weight = torch.zeros(1, n_assets + 1, device=device)
    base_cash_weight[:, 0] = 1.0

    logs = []
    weight_list = []

    for t in range(win_len, T - 1):
        price_t = torch.tensor(prices[t], device=device).unsqueeze(0)
        price_next = torch.tensor(prices[t + 1], device=device).unsqueeze(0)

        risky_value_t = q_hold * price_t / V_NOM
        risky_value_next = q_hold * price_next / V_NOM
        wealth_t = torch.clamp(torch.sum(risky_value_t, dim=-1, keepdim=True) + cash_rate - initial_cost, min=EPS_WEALTH)
        W_next_raw = torch.sum(risky_value_next, dim=-1, keepdim=True) + cash_rate - initial_cost
        bankrupt = W_next_raw <= EPS_WEALTH
        W_next_clamped = torch.clamp(W_next_raw, min=EPS_WEALTH)
        log_term = torch.log(W_next_clamped) - torch.log(wealth_t + EPS_WEALTH)
        gross = W_next_clamped / (wealth_t + EPS_WEALTH)
        log_gross = torch.log(torch.clamp(gross, min=EPS_GROSS))
        W_peak_next = torch.maximum(W_peak_prev, W_next_clamped)
        drawdown = 1.0 - W_next_clamped / (W_peak_next + EPS_WEALTH)

        w_exec = portfolio_weights_from_shares(q_hold, price_t, wealth_t)
        turnover = torch.sum(torch.abs(w_exec - base_cash_weight), dim=-1, keepdim=True) if t == win_len else torch.zeros_like(W_prev)
        pen_cash = torch.zeros_like(W_prev)
        pen_dd = cfg.lambda_dd * drawdown
        pen_turnover = cfg.lambda_turnover * turnover
        reward = log_term - pen_dd - pen_turnover

        W_next = torch.where(bankrupt, torch.zeros_like(W_next_raw), W_next_raw)
        W_prev = W_next
        weight_list.append(w_exec.squeeze(0).cpu().numpy())
        logs.append({
            "timestamp": timestamps.iloc[t],
            "strategy": "buy_and_hold",
            "wealth": W_prev.item(),
            "reward": reward.item(),
            "log_term": log_term.item(),
            "log_gross": log_gross.item(),
            "gross": gross.item(),
            "bankrupt": bool(bankrupt.item()),
            "cost_total_rate": float(c_tot.item()) if t == win_len else 0.0,
            "c_impact": float(c_impact.item()) if t == win_len else 0.0,
            "pen_cash": pen_cash.item(),
            "pen_dd": pen_dd.item(),
            "pen_turnover": pen_turnover.item(),
            "turnover": turnover.item(),
            "drawdown": drawdown.item(),
            "W_peak": W_peak_next.item(),
            "w0": w_exec[:, :1].item(),
            "liquidity_clip_fraction": execution.liquidity_clip_fraction.item() if t == win_len else 0.0,
            "liquidity_max_participation": execution.liquidity_max_participation.item() if t == win_len else 0.0,
        })
        if bool(bankrupt.item()):
            break
        W_peak_prev = W_peak_next.detach()

    df = pd.DataFrame(logs)
    if weight_list:
        W_arr = np.stack(weight_list, axis=0)
        for i in range(W_arr.shape[1]):
            df[f"w{i}"] = W_arr[:, i]
        np.save(out_dir / "eval_weights.npy", W_arr)
    df.to_csv(out_dir / "eval.csv", index=False)
    metrics = compute_eval_metrics(df, ann=252.0)
    (out_dir / "eval_metrics.json").write_text(json.dumps(metrics, indent=2))


def run_baseline_suite(
    cfg: Config,
    prices: np.ndarray,
    returns: np.ndarray,
    volumes: np.ndarray,
    timestamps: pd.Series,
    win_len: int,
    out_root: Path,
    device: torch.device,
) -> None:
    out_root.mkdir(parents=True, exist_ok=True)

    run_buy_and_hold_backtest(cfg, prices, returns, volumes, timestamps, win_len, out_root / "buy_and_hold", device)
    run_rebalanced = lambda name, fn: _run_rebalanced_baseline_backtest(
        cfg, prices, returns, volumes, timestamps, win_len, out_root / name, device, name, fn
    )
    run_rebalanced("equal_weight", lambda _t: _equal_weight_target(prices.shape[1]))
    run_rebalanced("risk_parity", lambda t: _risk_parity_weights(returns[max(1, t - win_len):t]))
    run_rebalanced("min_vol", lambda t: _min_vol_weights(returns[max(1, t - win_len):t]))


@torch.no_grad()
def run_equal_weight_backtest(
    cfg: Config,
    prices: np.ndarray,
    returns: np.ndarray,
    volumes: np.ndarray,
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
    W_peak_prev = torch.ones(1, 1, device=device)
    drawdown_prev = torch.zeros(1, 1, device=device)
    cash_age_prev = torch.zeros(1, 1, device=device)
    turn_prev = torch.zeros(1, 1, device=device)
    cost_ante_prev = torch.zeros(1, n_assets, device=device)
    cost_post_prev = torch.zeros(1, n_assets, device=device)

    logs = []
    weight_list = []

    for t in range(win_len, T - 1):
        r_next = torch.tensor(returns[t + 1], device=device).unsqueeze(0)
        price_t = torch.tensor(prices[t], device=device).unsqueeze(0)
        w_prev = portfolio_weights_from_shares(q_prev, price_t, W_prev)

        adv_t = torch.tensor(volumes[t], device=device).unsqueeze(0)
        execution = execute_weights_with_costs(
            w_exec,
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
        c_post = execution.c_post
        c_ante = execution.c_ante
        c_impact = execution.c_impact
        c_tot = execution.c_tot

        w_exec_risk = w_exec[:, 1:]
        g = torch.sum(w_exec_risk * r_next, dim=-1, keepdim=True)
        gross = 1.0 + g
        c_post = cfg.cost_scale * c_post
        c_ante = cfg.cost_scale * c_ante
        c_impact = cfg.cost_scale * c_impact
        c_tot = cfg.cost_scale * c_tot

        W_next_raw = W_prev * gross - c_tot
        bankrupt = W_next_raw <= EPS_WEALTH

        W_next_clamped = torch.clamp(W_next_raw, min=EPS_WEALTH)
        log_term = torch.log(W_next_clamped) - torch.log(W_prev + EPS_WEALTH)
        W_peak_next = torch.maximum(W_peak_prev, W_next_clamped)
        drawdown = 1.0 - W_next_clamped / (W_peak_next + EPS_WEALTH)
        w0 = w_exec[:, :1]
        cash_holding = (w0 >= cfg.cash_tau).float()
        cash_age = cash_holding * (cash_age_prev + 1.0)
        pen_cash = cfg.lambda_cash * w0 * cash_age
        pen_dd = cfg.lambda_dd * drawdown

        turnover = torch.sum(torch.abs(w_exec - w_prev), dim=-1, keepdim=True)
        pen_turnover = cfg.lambda_turnover * turnover
        reward = log_term - pen_cash - pen_dd - pen_turnover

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
            "c_impact": c_impact.item(),
            "pen_cash": pen_cash.item(),
            "pen_dd": pen_dd.item(),
            "pen_turnover": pen_turnover.item(),
            "turnover": turnover.item(),
            "drawdown": drawdown.item(),
            "W_peak": W_peak_next.item(),
            "w0": w0.item(),
            "liquidity_clip_fraction": execution.liquidity_clip_fraction.item(),
            "liquidity_max_participation": execution.liquidity_max_participation.item(),
        })

        if bool(bankrupt.item()):
            break
        q_prev = q.detach()
        W_peak_prev = W_peak_next.detach()
        drawdown_prev = drawdown.detach()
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
