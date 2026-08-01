from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import Config, EPS, EPS_WEALTH


def _configure_matplotlib_cache() -> None:
    cache_root = Path(os.environ.get("FPPO_CACHE_DIR", str(Path(tempfile.gettempdir()) / "fppo")))
    mpl_dir = cache_root / "matplotlib"
    xdg_dir = cache_root / "xdg-cache"
    fontconfig_dir = xdg_dir / "fontconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    xdg_dir.mkdir(parents=True, exist_ok=True)
    fontconfig_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    os.environ.setdefault("XDG_CACHE_HOME", str(xdg_dir))


_configure_matplotlib_cache()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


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
    realized_wealth = (
        df["wealth"].astype(float).to_numpy()
        if "wealth" in df.columns
        else np.array([], dtype=np.float64)
    )
    wealth = (
        np.concatenate([np.array([1.0], dtype=np.float64), realized_wealth])
        if realized_wealth.size
        else np.array([], dtype=np.float64)
    )
    ret = (
        wealth[1:] / np.maximum(wealth[:-1], EPS_WEALTH) - 1.0
        if wealth.size >= 2
        else np.array([], dtype=np.float64)
    )

    peak = np.maximum.accumulate(wealth) if wealth.size else np.array([], dtype=np.float64)
    dd = (
        wealth / np.maximum(peak, EPS_WEALTH) - 1.0
        if wealth.size
        else np.array([], dtype=np.float64)
    )
    mdd = float(dd.min()) if dd.size else 0.0

    n = float(ret.size)
    total_return = float(wealth[-1] - 1.0) if wealth.size else 0.0
    cagr = float(
        (wealth[-1] / max(wealth[0], EPS_WEALTH)) ** (ann / max(n, 1.0))
        - 1.0
    ) if wealth.size >= 2 else 0.0

    mu = float(ret.mean()) if ret.size else 0.0
    sig = float(ret.std(ddof=0)) if ret.size else 0.0
    ann_vol = float(sig * math.sqrt(ann)) if ret.size else 0.0
    sharpe = float((mu / (sig + 1e-12)) * math.sqrt(ann)) if ret.size else 0.0

    downside_deviation = (
        float(np.sqrt(np.mean(np.minimum(ret, 0.0) ** 2)))
        if ret.size
        else 0.0
    )
    sortino = (
        float((mu / (downside_deviation + 1e-12)) * math.sqrt(ann))
        if ret.size
        else 0.0
    )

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

    diagnostic_metrics: Dict[str, float] = {}
    for column in ("policy_entropy", "sigma_stat"):
        if column not in df.columns:
            continue
        values = pd.to_numeric(df[column], errors="coerce").dropna().to_numpy(dtype=float)
        if values.size:
            diagnostic_metrics[f"{column}_mean"] = float(values.mean())
            diagnostic_metrics[f"{column}_std"] = float(values.std(ddof=0))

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
        **diagnostic_metrics,
    }


def make_report(run_dir: Path, out_dir: Path, cfg: Config) -> None:
    rr = RunReader(run_dir)
    scalars = rr.read_scalars()
    viz = Viz(out_dir)

    viz.plot_series(
        scalars,
        keys=["reward_mean", "log_term_mean", "cost_total_rate_mean", "c_impact_mean", "pen_cash_mean", "pen_dd_mean", "pen_turnover_mean"],
        title="Reward decomposition",
        fname="train_reward_decomp.png",
    )
    viz.plot_series(
        scalars,
        keys=["reward_env_mean", "reward_env_mu_mean", "log_term_mean", "log_term_mu_mean"],
        title="Sampled vs mean reward terms",
        fname="train_reward_sample_vs_mean.png",
    )
    viz.plot_series(
        scalars,
        keys=["cost_total_rate_mean", "cost_total_rate_mu_mean", "pen_turnover_mean", "pen_turnover_mu_mean"],
        title="Sampled vs mean cost and turnover penalties",
        fname="train_cost_turnover_sample_vs_mean.png",
    )
    viz.plot_series(
        scalars,
        keys=["turnover_mean"],
        title="L1 turnover",
        fname="train_turnover.png",
    )
    viz.plot_series(
        scalars,
        keys=["liquidity_clip_fraction_mean", "liquidity_max_participation_mean"],
        title="Liquidity diagnostics",
        fname="train_liquidity.png",
    )
    viz.plot_series(
        scalars,
        keys=["drawdown_mean"],
        title="Drawdown",
        fname="train_drawdown.png",
    )
    viz.plot_series(
        scalars,
        keys=["sigma_stat", "sigma_max_current", "ent_coef_current"],
        title="Exploration schedule and realized sigma",
        fname="train_sigma.png",
    )
    viz.plot_series(
        scalars,
        keys=["approx_kl", "clip_fraction", "kl_early_stop_count"],
        title="PPO update diagnostics",
        fname="train_ppo_update_diagnostics.png",
    )
    viz.plot_series(
        scalars,
        keys=["policy_entropy", "value_explained_var"],
        title="Policy entropy and value fit",
        fname="train_entropy_value_fit.png",
    )
    if any(
        key in scalars
        for key in (
            "market_aux_loss",
            "market_aux_return_loss",
            "market_aux_vol_loss",
            "market_aux_corr_loss",
        )
    ):
        viz.plot_series(
            scalars,
            keys=[
                "market_aux_loss",
                "market_aux_return_loss",
                "market_aux_vol_loss",
                "market_aux_corr_loss",
            ],
            title="Market-state auxiliary losses",
            fname="train_market_aux.png",
        )

    if any(key.startswith("market_state_") and key.endswith("_z_mean") for key in scalars):
        viz.plot_series(
            scalars,
            keys=[
                "market_state_recent_trend_z_mean",
                "market_state_recent_volatility_z_mean",
                "market_state_window_volatility_z_mean",
                "market_state_breadth_z_mean",
                "market_state_cross_section_dispersion_z_mean",
                "market_state_mean_pairwise_correlation_z_mean",
            ],
            title="M2.1 normalized market-state summaries",
            fname="train_market_state_summary.png",
        )

    viz.plot_series(
        scalars,
        keys=["S_real_mean", "S_target_mean", "short_lambda"],
        title="Short exposure (realized vs optional target)",
        fname="train_short_constraint.png",
    )
    viz.plot_series(
        scalars,
        keys=["S_real_mean", "S_real_mu_mean", "turnover_mean", "turnover_mu_mean"],
        title="Sampled vs mean action diagnostics",
        fname="train_action_mismatch.png",
    )
    viz.plot_series(
        scalars,
        keys=["S_real_gap_mean", "turnover_gap_mean", "cash_gap_mean", "s_gap_mean"],
        title="Sampled vs mean action gaps",
        fname="train_action_mismatch_gaps.png",
    )
    viz.plot_series(
        scalars,
        keys=["reward_env_gap_mean", "log_term_gap_mean", "gross_return_gap_mean"],
        title="Sampled vs mean reward gaps",
        fname="train_reward_mismatch_gaps.png",
    )
    viz.plot_series(
        scalars,
        keys=["risk_abs_exposure_mu_mean", "long_exposure_mu_mean", "net_risk_exposure_mu_mean", "max_abs_weight_mu_mean"],
        title="Mean action directional exposure",
        fname="train_mean_action_directionality.png",
    )
    viz.plot_series(
        scalars,
        keys=["weight_concentration_mean", "weight_concentration_mu_mean"],
        title="Portfolio concentration",
        fname="train_weight_concentration.png",
    )
    viz.plot_series(
        scalars,
        keys=["selection_ic_mean", "topk_hit_rate_mean", "active_assets_mean", "long_score_dispersion_mean"],
        title="Asset selection diagnostics",
        fname="train_asset_selection.png",
    )
    viz.plot_series(
        scalars,
        keys=["overlap_mean"],
        title="p/n overlap",
        fname="train_pn_overlap.png",
    )

    collapse = summarize_collapse(scalars, cfg)
    (out_dir / "collapse_summary.json").write_text(json.dumps(collapse, indent=2))
