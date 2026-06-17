from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import polars as pl
import torch

from .baselines import run_baseline_suite
from .config import Config, EPS_GROSS, EPS_WEALTH
from .data import build_feature_tensor, load_market_data
from .env import VectorizedPortfolioEnv
from .models import ActorCritic, PatchTST
from .portfolio import execute_weights_with_costs, knobs_to_weights, portfolio_weights_from_shares
from .ppo import build_h_from_xz, build_xz, collect_rollout, ppo_update
from .reporting import compute_eval_metrics, make_report
from .utils import featurize_all_assets, set_seed


def linear_anneal(start: float, end: float, step: int, total_steps: int) -> float:
    if total_steps <= 0:
        return end
    frac = min(max(step / float(total_steps), 0.0), 1.0)
    return float(start + frac * (end - start))


def train(cfg: Config) -> None:
    device = torch.device(cfg.device)
    set_seed(cfg.seed)

    prices, returns, volumes = load_market_data(cfg.data_path)
    features = build_feature_tensor(prices, returns, cfg)
    n_assets = prices.shape[1]

    env = VectorizedPortfolioEnv(prices, features, returns, volumes, cfg, device)
    patchtst = PatchTST(D_MODEL=cfg.d_model, PATCH_LEN=cfg.patch_len, N_HEADS=cfg.n_heads, N_LAYERS=cfg.n_layers).to(device)

    internal_dim = 3 * n_assets + 5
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
    ent_coef_start = cfg.ent_coef
    sigma_max_start = cfg.sigma_max

    for iter_k in range(cfg.max_iters):
        cfg.ent_coef = linear_anneal(ent_coef_start, cfg.ent_coef_final, iter_k, cfg.anneal_iters)
        cfg.sigma_max = linear_anneal(sigma_max_start, cfg.sigma_max_final, iter_k, cfg.anneal_iters)
        track_w = cfg.log_weights_every > 0 and (iter_k % cfg.log_weights_every == 0)
        buf, w_log = collect_rollout(env, policy, patchtst, cfg, lam_short=lam_short, track_weights=track_w)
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
            "short_lambda": lam_short,
            "short_g_mean": g_mean,
        }

        losses = ppo_update(policy, patchtst, opt, buf, cfg)
        log.update(losses)

        logs.append(log)
        pl.DataFrame(logs).write_csv(cfg.run_dir / "logs.csv")

        # simple console progress
        msg = f"[iter {iter_k}] reward={log['reward_mean']:.4f} env={log['reward_env_mean']:.4f} shortλ={log['short_lambda']:.3f} S_real={log['S_real_mean']:.4f} target={log['S_target_mean']:.4f} cost={log['cost_total_rate_mean']:.6f} turnover={log['turnover_mean']:.4f} sigma_med={log['sigma_stat']:.4f}"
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
        "cfg": saved_cfg,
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
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    # load checkpoint (defaults to run_dir/checkpoint.pt)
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

    prices, returns, volumes = load_market_data(cfg.data_path)
    features = build_feature_tensor(prices, returns, cfg)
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
    cfg.lambda_dd = saved_cfg.get("lambda_dd", cfg.lambda_dd)
    cfg.lambda_turnover = saved_cfg.get("lambda_turnover", cfg.lambda_turnover)
    cfg.impact_k = saved_cfg.get("impact_k", cfg.impact_k)
    cfg.impact_alpha = saved_cfg.get("impact_alpha", cfg.impact_alpha)
    cfg.adv_participation_limit = saved_cfg.get("adv_participation_limit", cfg.adv_participation_limit)
    cfg.short_target_frac = saved_cfg.get("short_target_frac", cfg.short_target_frac)
    cfg.sigma_min = saved_cfg.get("sigma_min", cfg.sigma_min)
    cfg.sigma_max = saved_cfg.get("sigma_max", cfg.sigma_max)
    s_min_frac = saved_cfg.get("s_min_frac", getattr(cfg, "s_min_frac", 0.0))

    patchtst = PatchTST(D_MODEL=d_model, PATCH_LEN=patch_len, N_HEADS=n_heads, N_LAYERS=n_layers).to(device)
    patchtst.load_state_dict(ckpt["patchtst"])

    internal_dim = 3 * n_assets + 5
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
    W_peak_prev = torch.ones(1, 1, device=device)
    drawdown_prev = torch.zeros(1, 1, device=device)
    cash_age_prev = torch.zeros(1, 1, device=device)
    turn_prev = torch.zeros(1, 1, device=device)
    cost_ante_prev = torch.zeros(1, n_assets, device=device)
    cost_post_prev = torch.zeros(1, n_assets, device=device)

    logs = []
    weight_list = []
    timestamps = pd.read_csv(cfg.data_path)["timestamp"]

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
        h = build_h_from_xz(x, z, patchtst)

        mu_a, sigma_a, v = policy(h)
        a = mu_a  # deterministic mean action
        w_exec, c, s, tilde_w, p, n = knobs_to_weights(a, S_MAX=S_MAX, s_min_frac=s_min_frac)

        r_next = torch.tensor(returns[t + 1], device=device).unsqueeze(0)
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
        dq = execution.dq
        c_post = execution.c_post
        c_ante = execution.c_ante
        c_impact = execution.c_impact
        c_tot = execution.c_tot

        w_exec_risk = w_exec[:, 1:]
        S_real = torch.relu(-w_exec_risk).sum(dim=-1, keepdim=True)
        S_target = cfg.short_target_frac * (1.0 - c)
        overlap = torch.sum(p * n, dim=-1, keepdim=True)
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
            "s": s.item(),
            "S_real": S_real.item(),
            "S_target": S_target.item(),
            "overlap": overlap.item(),
            "liquidity_clip_fraction": execution.liquidity_clip_fraction.item(),
            "liquidity_max_participation": execution.liquidity_max_participation.item(),
        })

        if bool(bankrupt.item()):
            break

        # update state
        w_prev = w_exec.detach()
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
        np.save(cfg.run_dir / "eval_weights.npy", W_arr)
    df.to_csv(cfg.run_dir / "eval.csv", index=False)

    # backtest metrics (daily frequency)
    eval_dir = cfg.run_dir / "eval_plots"
    eval_dir.mkdir(parents=True, exist_ok=True)
    metrics = compute_eval_metrics(df, ann=252.0)
    (eval_dir / "eval_metrics.json").write_text(json.dumps(metrics, indent=2))

    run_baseline_suite(cfg, prices, returns, volumes, timestamps, win_len, cfg.run_dir, device)
    from .validation import main as make_validation_plots

    make_validation_plots(["--run-dir", str(cfg.run_dir)])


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
    parser.add_argument("--ent-coef", type=float, default=Config.ent_coef)
    parser.add_argument("--ent-coef-final", type=float, default=Config.ent_coef_final)
    parser.add_argument("--sigma-min", type=float, default=Config.sigma_min)
    parser.add_argument("--sigma-max", type=float, default=Config.sigma_max)
    parser.add_argument("--sigma-max-final", type=float, default=Config.sigma_max_final)
    parser.add_argument("--anneal-iters", type=int, default=Config.anneal_iters)
    # portfolio mapping / short controls
    parser.add_argument("--l-max", type=float, default=Config.l_max)
    parser.add_argument("--cash-tau", type=float, default=Config.cash_tau)
    parser.add_argument("--lambda-cash", type=float, default=Config.lambda_cash)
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
    parser.add_argument("--target-kl", type=float, default=Config.target_kl, help="Stop PPO update early when approximate KL exceeds this value; use 0 to disable")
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
        ent_coef=args.ent_coef,
        device=args.device,
        episode_length=args.episode_length,
        sigma_min=args.sigma_min,
        sigma_max=args.sigma_max,
        l_max=args.l_max,
        cash_tau=args.cash_tau,
        lambda_cash=args.lambda_cash,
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
        target_kl=args.target_kl,
        ent_coef_final=args.ent_coef_final,
        sigma_max_final=args.sigma_max_final,
        anneal_iters=args.anneal_iters,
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
