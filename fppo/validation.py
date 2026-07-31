"""
Visualize FPPO backtest artifacts.
Reads eval.csv, eval_weights.npy, and eval_metrics.json, then saves figures.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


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


EPS = 1e-12
GENERATED_PLOT_NAMES = {
    "cash_weight.png",
    "cost_total_rate.png",
    "drawdown.png",
    "gross_exposure.png",
    "metrics_table.png",
    "net_exposure.png",
    "return_hist.png",
    "rolling_sharpe.png",
    "rolling_vol.png",
    "selection_active_assets.png",
    "selection_ic.png",
    "selection_topk_hit_rate.png",
    "selection_score_dispersion.png",
    "policy_entropy.png",
    "sigma_stat.png",
    "turnover.png",
    "wealth.png",
}


def _load_eval_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing eval.csv at {path}")
    return pd.read_csv(path)


def _clear_generated_outputs(out_dir: Path) -> None:
    for path in out_dir.glob("*.png"):
        if path.name in GENERATED_PLOT_NAMES or path.name.startswith("weights_heatmap_"):
            path.unlink()
    summary_path = out_dir / "validation_summary.json"
    if summary_path.exists():
        summary_path.unlink()


def _load_weights(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing eval_weights.npy at {path}")
    return np.load(path)


def _load_metrics(path: Path) -> Dict[str, float]:
    if not path.exists():
        raise FileNotFoundError(f"Missing eval_metrics.json at {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _weights_from_df(df: pd.DataFrame) -> Optional[np.ndarray]:
    w_cols = [c for c in df.columns if c.startswith("w") and c[1:].isdigit()]
    if not w_cols:
        return None

    def sort_key(col: str):
        idx = col[1:]
        return int(idx) if idx.isdigit() else idx

    w_cols = sorted(w_cols, key=sort_key)
    return df[w_cols].to_numpy(dtype=float)


def _align_xy(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = min(len(x), len(y))
    return x[:n], y[:n]


def _wealth_diagnostics(wealth: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return realized returns and drawdown relative to initial wealth 1."""
    wealth = np.asarray(wealth, dtype=np.float64)
    if wealth.size == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    wealth_with_initial = np.concatenate([[1.0], wealth])
    returns = (
        wealth_with_initial[1:] / np.maximum(wealth_with_initial[:-1], EPS)
        - 1.0
    )
    peaks = np.maximum.accumulate(wealth_with_initial)
    drawdown = wealth_with_initial[1:] / np.maximum(peaks[1:], EPS) - 1.0
    return returns, drawdown


def _build_time_index(df: pd.DataFrame) -> Tuple[np.ndarray, str]:
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        if not ts.isna().all():
            return ts.to_numpy(), "time"
    return np.arange(len(df)), "step"


def _plot_line(x: np.ndarray, y: np.ndarray, title: str, out_path: Path, xlabel: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, y)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_multi_line(series: Dict[str, Tuple[np.ndarray, np.ndarray]], title: str, out_path: Path, xlabel: str) -> None:
    if not series:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, (x, y) in series.items():
        ax.plot(x, y, label=label)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_hist(data: np.ndarray, title: str, out_path: Path, bins: int = 60) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(data, bins=bins)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_multi_hist(series: Dict[str, np.ndarray], title: str, out_path: Path, bins: int = 60) -> None:
    if not series:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    added = False
    for label, data in series.items():
        if data.size == 0:
            continue
        ax.hist(data, bins=bins, alpha=0.4, label=label, density=True)
        added = True
    if added:
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_path)
    plt.close(fig)


def _plot_two_lines(
    x: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
    label1: str,
    label2: str,
    title: str,
    out_path: Path,
    xlabel: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, y1, label=label1)
    ax.plot(x, y2, label=label2)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_metrics_table(metrics_by_label: Dict[str, Dict[str, float]], out_path: Path) -> None:
    if not metrics_by_label:
        return
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.axis("off")
    labels = list(metrics_by_label.keys())
    keys = sorted({k for metrics in metrics_by_label.values() for k in metrics.keys()})
    rows = []
    for k in keys:
        row = [k]
        for label in labels:
            v = metrics_by_label[label].get(k, "")
            if isinstance(v, float):
                row.append(f"{v:.6g}")
            else:
                row.append(str(v))
        rows.append(row)
    table = ax.table(cellText=rows, colLabels=["Metric"] + labels, loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.2)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _pretty_baseline_label(name: str) -> str:
    mapping = {
        "buy_and_hold": "Buy-and-Hold",
        "equal_weight": "Equal Weight",
        "risk_parity": "Risk Parity",
        "min_vol": "Min-Vol",
    }
    return mapping.get(name, name.replace("_", " ").title())


def _ingest_run_series(
    label: str,
    df: pd.DataFrame,
    weights: Optional[np.ndarray],
    x: np.ndarray,
    args,
    series_wealth: Dict[str, Tuple[np.ndarray, np.ndarray]],
    series_drawdown: Dict[str, Tuple[np.ndarray, np.ndarray]],
    series_roll_vol: Dict[str, Tuple[np.ndarray, np.ndarray]],
    series_roll_sharpe: Dict[str, Tuple[np.ndarray, np.ndarray]],
    series_turnover: Dict[str, Tuple[np.ndarray, np.ndarray]],
    series_cost: Dict[str, Tuple[np.ndarray, np.ndarray]],
    series_cash: Dict[str, Tuple[np.ndarray, np.ndarray]],
    series_net: Dict[str, Tuple[np.ndarray, np.ndarray]],
    series_gross: Dict[str, Tuple[np.ndarray, np.ndarray]],
    series_returns: Dict[str, np.ndarray],
    series_selection_ic: Dict[str, Tuple[np.ndarray, np.ndarray]],
    series_topk_hit_rate: Dict[str, Tuple[np.ndarray, np.ndarray]],
    series_active_assets: Dict[str, Tuple[np.ndarray, np.ndarray]],
    series_score_dispersion: Dict[str, Tuple[np.ndarray, np.ndarray]],
    series_policy_entropy: Dict[str, Tuple[np.ndarray, np.ndarray]],
    series_sigma_stat: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> None:
    if "wealth" in df.columns:
        wealth = df["wealth"].astype(float).to_numpy()
        ax_x, ax_w = _align_xy(x, wealth)
        series_wealth[label] = (ax_x, ax_w)

        ret, dd = _wealth_diagnostics(ax_w)
        if dd.size:
            series_drawdown[label] = (ax_x, dd)

        if ret.size:
            series_returns[label] = ret

            window = args.rolling_window
            if len(ret) >= window:
                r = pd.Series(ret)
                r_mean = r.rolling(window).mean().to_numpy()
                r_std = r.rolling(window).std(ddof=0).to_numpy()
                roll_vol = np.sqrt(args.freq) * r_std
                roll_sharpe = np.sqrt(args.freq) * (r_mean / (r_std + EPS))
                t_ret = ax_x
                t_roll = t_ret[window - 1 :]
                roll_vol = roll_vol[window - 1 :]
                roll_sharpe = roll_sharpe[window - 1 :]
                series_roll_vol[label] = (t_roll, roll_vol)
                series_roll_sharpe[label] = (t_roll, roll_sharpe)

    if "turnover" in df.columns:
        tx, ty = _align_xy(x, df["turnover"].astype(float).to_numpy())
        series_turnover[label] = (tx, ty)
    if "cost_total_rate" in df.columns:
        cx, cy = _align_xy(x, df["cost_total_rate"].astype(float).to_numpy())
        series_cost[label] = (cx, cy)
    if "selection_ic" in df.columns:
        sx, sy = _align_xy(x, df["selection_ic"].astype(float).to_numpy())
        series_selection_ic[label] = (sx, sy)
    if "topk_hit_rate" in df.columns:
        tx, ty = _align_xy(x, df["topk_hit_rate"].astype(float).to_numpy())
        series_topk_hit_rate[label] = (tx, ty)
    if "active_assets" in df.columns:
        ax, ay = _align_xy(x, df["active_assets"].astype(float).to_numpy())
        series_active_assets[label] = (ax, ay)
    if "long_score_dispersion" in df.columns:
        dx, dy = _align_xy(x, df["long_score_dispersion"].astype(float).to_numpy())
        series_score_dispersion[label] = (dx, dy)
    if "policy_entropy" in df.columns:
        px, py = _align_xy(x, df["policy_entropy"].astype(float).to_numpy())
        series_policy_entropy[label] = (px, py)
    if "sigma_stat" in df.columns:
        sx, sy = _align_xy(x, df["sigma_stat"].astype(float).to_numpy())
        series_sigma_stat[label] = (sx, sy)

    weights_arr = weights if weights is not None else _weights_from_df(df)
    if weights_arr is not None and weights_arr.ndim == 2 and weights_arr.shape[1] >= 1:
        w0 = weights_arr[:, 0]
        w_risk = weights_arr[:, 1:] if weights_arr.shape[1] > 1 else np.zeros((weights_arr.shape[0], 0))
        net_exp = w_risk.sum(axis=1) if w_risk.size else np.zeros_like(w0)
        gross_exp = np.abs(w_risk).sum(axis=1) if w_risk.size else np.zeros_like(w0)
        wx, w0 = _align_xy(x, w0)
        series_cash[label] = (wx, w0)
        nx, net_exp = _align_xy(x, net_exp)
        series_net[label] = (nx, net_exp)
        gx, gross_exp = _align_xy(x, gross_exp)
        series_gross[label] = (gx, gross_exp)


def main(argv: List[str] | None = None) -> Dict[str, object]:
    parser = argparse.ArgumentParser(description="Visualize FPPO backtest artifacts")
    parser.add_argument("--run-dir", type=Path, default=Path("runs/fppo_test"))
    parser.add_argument("--baseline-dir", type=Path, default=None)
    parser.add_argument("--baseline-dirs", type=Path, nargs="*", default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--metrics-path", type=Path, default=None)
    parser.add_argument("--agent-label", type=str, default="agent")
    parser.add_argument("--baseline-label", type=str, default="equal_weight")
    parser.add_argument("--freq", type=int, default=252, help="Annualization frequency (daily=252)")
    parser.add_argument("--rolling-window", type=int, default=63, help="Rolling window (days)")
    parser.add_argument("--bins", type=int, default=60, help="Histogram bins")
    args = parser.parse_args(argv)

    run_dir = args.run_dir
    out_dir = args.out_dir or (run_dir / "validation_plots")
    out_dir.mkdir(parents=True, exist_ok=True)
    _clear_generated_outputs(out_dir)

    eval_csv = run_dir / "eval.csv"
    eval_weights = run_dir / "eval_weights.npy"
    metrics_path = args.metrics_path or (run_dir / "eval_plots" / "eval_metrics.json")

    df = _load_eval_csv(eval_csv)
    metrics = _load_metrics(metrics_path)
    weights = _load_weights(eval_weights)

    agent_x, xlabel = _build_time_index(df)

    series_wealth = {}
    series_drawdown = {}
    series_roll_vol = {}
    series_roll_sharpe = {}
    series_turnover = {}
    series_cost = {}
    series_cash = {}
    series_net = {}
    series_gross = {}
    series_returns = {}
    series_selection_ic = {}
    series_topk_hit_rate = {}
    series_active_assets = {}
    series_score_dispersion = {}
    series_policy_entropy = {}
    series_sigma_stat = {}

    _ingest_run_series(
        args.agent_label,
        df,
        weights,
        agent_x,
        args,
        series_wealth,
        series_drawdown,
        series_roll_vol,
        series_roll_sharpe,
        series_turnover,
        series_cost,
        series_cash,
        series_net,
        series_gross,
        series_returns,
        series_selection_ic,
        series_topk_hit_rate,
        series_active_assets,
        series_score_dispersion,
        series_policy_entropy,
        series_sigma_stat,
    )

    default_baseline_names = ["buy_and_hold", "equal_weight", "risk_parity", "min_vol"]
    baseline_specs: list[tuple[str, Path]] = []
    if args.baseline_dirs:
        for idx, baseline_dir in enumerate(args.baseline_dirs):
            label = _pretty_baseline_label(baseline_dir.name)
            baseline_specs.append((label, baseline_dir))
    elif args.baseline_dir is not None:
        baseline_specs.append((args.baseline_label, args.baseline_dir))
    else:
        for name in default_baseline_names:
            candidate = run_dir / name
            if candidate.exists():
                baseline_specs.append((_pretty_baseline_label(name), candidate))
        if not baseline_specs:
            candidate = run_dir / "equal_weight"
            if candidate.exists():
                baseline_specs.append((args.baseline_label, candidate))

    metrics_by_label = {args.agent_label: metrics}
    included_baselines = []
    for label, baseline_dir in baseline_specs:
        baseline_csv = baseline_dir / "eval.csv"
        baseline_weights_path = baseline_dir / "eval_weights.npy"
        baseline_metrics_path = baseline_dir / "eval_metrics.json"

        baseline_df = _load_eval_csv(baseline_csv)
        baseline_metrics = _load_metrics(baseline_metrics_path)
        if baseline_weights_path.exists():
            baseline_weights = _load_weights(baseline_weights_path)
        else:
            baseline_weights = _weights_from_df(baseline_df)
        baseline_x, _ = _build_time_index(baseline_df)

        _ingest_run_series(
            label,
            baseline_df,
            baseline_weights,
            baseline_x,
            args,
            series_wealth,
            series_drawdown,
            series_roll_vol,
            series_roll_sharpe,
            series_turnover,
            series_cost,
            series_cash,
            series_net,
            series_gross,
            series_returns,
            series_selection_ic,
            series_topk_hit_rate,
            series_active_assets,
            series_score_dispersion,
            series_policy_entropy,
            series_sigma_stat,
        )
        metrics_by_label[label] = baseline_metrics
        included_baselines.append({"label": label, "dir": str(baseline_dir)})

    _plot_multi_line(series_wealth, "Wealth", out_dir / "wealth.png", xlabel)
    _plot_multi_line(series_drawdown, "Drawdown", out_dir / "drawdown.png", xlabel)
    _plot_multi_hist(series_returns, "Daily return distribution", out_dir / "return_hist.png", bins=args.bins)
    _plot_multi_line(series_roll_vol, f"Rolling Volatility (window={args.rolling_window})", out_dir / "rolling_vol.png", xlabel)
    _plot_multi_line(series_roll_sharpe, f"Rolling Sharpe (window={args.rolling_window})", out_dir / "rolling_sharpe.png", xlabel)
    _plot_multi_line(
        series_turnover,
        "L1 Turnover",
        out_dir / "turnover.png",
        xlabel,
    )
    _plot_multi_line(series_cost, "Cost Total Rate", out_dir / "cost_total_rate.png", xlabel)
    _plot_multi_line(series_selection_ic, "Selection IC", out_dir / "selection_ic.png", xlabel)
    _plot_multi_line(series_topk_hit_rate, "Top-k Hit Rate", out_dir / "selection_topk_hit_rate.png", xlabel)
    _plot_multi_line(series_active_assets, "Active Assets", out_dir / "selection_active_assets.png", xlabel)
    _plot_multi_line(series_score_dispersion, "Long Score Dispersion", out_dir / "selection_score_dispersion.png", xlabel)
    _plot_multi_line(series_policy_entropy, "Policy Entropy (market time)", out_dir / "policy_entropy.png", xlabel)
    _plot_multi_line(series_sigma_stat, "Policy Sigma (market time)", out_dir / "sigma_stat.png", xlabel)
    _plot_multi_line(series_cash, "Cash Weight (w0)", out_dir / "cash_weight.png", xlabel)
    _plot_multi_line(series_net, "Net Risk Exposure", out_dir / "net_exposure.png", xlabel)
    _plot_multi_line(series_gross, "Gross Risk Exposure", out_dir / "gross_exposure.png", xlabel)

    if weights is not None and weights.ndim == 2 and weights.shape[1] > 1:
        fig, ax = plt.subplots(figsize=(9, 4))
        im = ax.imshow(weights[:, 1:].T, aspect="auto")
        ax.set_title("Agent risky weights heatmap (asset x time)")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(out_dir / "weights_heatmap_agent.png")
        plt.close(fig)

    for label, baseline_dir in baseline_specs:
        baseline_weights_path = baseline_dir / "eval_weights.npy"
        if baseline_weights_path.exists():
            baseline_weights = _load_weights(baseline_weights_path)
        else:
            baseline_df = _load_eval_csv(baseline_dir / "eval.csv")
            baseline_weights = _weights_from_df(baseline_df)
        if baseline_weights is not None and baseline_weights.ndim == 2 and baseline_weights.shape[1] > 1:
            fig, ax = plt.subplots(figsize=(9, 4))
            im = ax.imshow(baseline_weights[:, 1:].T, aspect="auto")
            ax.set_title(f"{label} risky weights heatmap (asset x time)")
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(out_dir / f"weights_heatmap_{label.replace(' ', '_').lower()}.png")
            plt.close(fig)

    _plot_metrics_table(metrics_by_label, out_dir / "metrics_table.png")

    summary = {
        "run_dir": str(run_dir),
        "out_dir": str(out_dir),
        "agent_label": args.agent_label,
        "baseline_labels": [item["label"] for item in included_baselines],
        "baseline_dirs": [item["dir"] for item in included_baselines],
        "metrics_labels": list(metrics_by_label.keys()),
        "plot_files": sorted(path.name for path in out_dir.glob("*.png")),
    }
    (out_dir / "validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    baseline_msg = ", ".join(summary["baseline_labels"]) if summary["baseline_labels"] else "none"
    print(f"Validation plots written to {out_dir} with baselines: {baseline_msg}")
    return summary


if __name__ == "__main__":
    main()
