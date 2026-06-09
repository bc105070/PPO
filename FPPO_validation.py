"""
Visualize FPPO backtest artifacts.
Reads eval.csv, eval_weights.npy, and eval_metrics.json, then saves figures.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


EPS = 1e-12


def _load_eval_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing eval.csv at {path}")
    return pd.read_csv(path)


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
    w_cols = [c for c in df.columns if c.startswith("w")]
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize FPPO backtest artifacts")
    parser.add_argument("--run-dir", type=Path, default=Path("runs/fppo_test"))
    parser.add_argument("--baseline-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--metrics-path", type=Path, default=None)
    parser.add_argument("--agent-label", type=str, default="agent")
    parser.add_argument("--baseline-label", type=str, default="equal_weight")
    parser.add_argument("--freq", type=int, default=252, help="Annualization frequency (daily=252)")
    parser.add_argument("--rolling-window", type=int, default=63, help="Rolling window (days)")
    parser.add_argument("--bins", type=int, default=60, help="Histogram bins")
    args = parser.parse_args()

    run_dir = args.run_dir
    out_dir = args.out_dir or (run_dir / "validation_plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_csv = run_dir / "eval.csv"
    eval_weights = run_dir / "eval_weights.npy"
    metrics_path = args.metrics_path or (run_dir / "eval_plots" / "eval_metrics.json")

    baseline_dir = args.baseline_dir or (run_dir / "equal_weight")
    baseline_csv = baseline_dir / "eval.csv"
    baseline_weights_path = baseline_dir / "eval_weights.npy"
    baseline_metrics_path = baseline_dir / "eval_metrics.json"

    df = _load_eval_csv(eval_csv)
    metrics = _load_metrics(metrics_path)
    weights = _load_weights(eval_weights)

    baseline_df = _load_eval_csv(baseline_csv)
    baseline_metrics = _load_metrics(baseline_metrics_path)
    if baseline_weights_path.exists():
        baseline_weights = _load_weights(baseline_weights_path)
    else:
        baseline_weights = _weights_from_df(baseline_df)

    agent_x, xlabel = _build_time_index(df)
    baseline_x, _ = _build_time_index(baseline_df)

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

    # Agent series
    if "wealth" in df.columns:
        wealth = df["wealth"].astype(float).to_numpy()
        ax_x, ax_w = _align_xy(agent_x, wealth)
        series_wealth[args.agent_label] = (ax_x, ax_w)

        peak = np.maximum.accumulate(ax_w) if len(ax_w) else np.array([])
        dd = (ax_w / (peak + EPS) - 1.0) if len(ax_w) else np.array([])
        if dd.size:
            series_drawdown[args.agent_label] = (ax_x, dd)

        if len(ax_w) >= 2:
            ret = ax_w[1:] / (ax_w[:-1] + EPS) - 1.0
            series_returns[args.agent_label] = ret

            window = args.rolling_window
            if len(ret) >= window:
                r = pd.Series(ret)
                r_mean = r.rolling(window).mean().to_numpy()
                r_std = r.rolling(window).std(ddof=0).to_numpy()
                roll_vol = np.sqrt(args.freq) * r_std
                roll_sharpe = np.sqrt(args.freq) * (r_mean / (r_std + EPS))
                t_ret = ax_x[1:] if len(ax_x) >= 2 else np.arange(len(ret))
                t_roll = t_ret[window - 1 :]
                roll_vol = roll_vol[window - 1 :]
                roll_sharpe = roll_sharpe[window - 1 :]
                series_roll_vol[args.agent_label] = (t_roll, roll_vol)
                series_roll_sharpe[args.agent_label] = (t_roll, roll_sharpe)

    if "turnover" in df.columns:
        tx, ty = _align_xy(agent_x, df["turnover"].astype(float).to_numpy())
        series_turnover[args.agent_label] = (tx, ty)
    if "cost_total_rate" in df.columns:
        cx, cy = _align_xy(agent_x, df["cost_total_rate"].astype(float).to_numpy())
        series_cost[args.agent_label] = (cx, cy)

    weights_arr = weights
    if weights_arr is None:
        weights_arr = _weights_from_df(df)
    if weights_arr is not None and weights_arr.ndim == 2 and weights_arr.shape[1] >= 1:
        w0 = weights_arr[:, 0]
        w_risk = weights_arr[:, 1:] if weights_arr.shape[1] > 1 else np.zeros((weights_arr.shape[0], 0))
        net_exp = w_risk.sum(axis=1) if w_risk.size else np.zeros_like(w0)
        gross_exp = np.abs(w_risk).sum(axis=1) if w_risk.size else np.zeros_like(w0)
        wx, w0 = _align_xy(agent_x, w0)
        series_cash[args.agent_label] = (wx, w0)
        nx, net_exp = _align_xy(agent_x, net_exp)
        series_net[args.agent_label] = (nx, net_exp)
        gx, gross_exp = _align_xy(agent_x, gross_exp)
        series_gross[args.agent_label] = (gx, gross_exp)

    # Baseline series
    if "wealth" in baseline_df.columns:
        b_wealth = baseline_df["wealth"].astype(float).to_numpy()
        bx, bw = _align_xy(baseline_x, b_wealth)
        series_wealth[args.baseline_label] = (bx, bw)

        b_peak = np.maximum.accumulate(bw) if len(bw) else np.array([])
        b_dd = (bw / (b_peak + EPS) - 1.0) if len(bw) else np.array([])
        if b_dd.size:
            series_drawdown[args.baseline_label] = (bx, b_dd)

        if len(bw) >= 2:
            b_ret = bw[1:] / (bw[:-1] + EPS) - 1.0
            series_returns[args.baseline_label] = b_ret

            window = args.rolling_window
            if len(b_ret) >= window:
                r = pd.Series(b_ret)
                r_mean = r.rolling(window).mean().to_numpy()
                r_std = r.rolling(window).std(ddof=0).to_numpy()
                roll_vol = np.sqrt(args.freq) * r_std
                roll_sharpe = np.sqrt(args.freq) * (r_mean / (r_std + EPS))
                t_ret = bx[1:] if len(bx) >= 2 else np.arange(len(b_ret))
                t_roll = t_ret[window - 1 :]
                roll_vol = roll_vol[window - 1 :]
                roll_sharpe = roll_sharpe[window - 1 :]
                series_roll_vol[args.baseline_label] = (t_roll, roll_vol)
                series_roll_sharpe[args.baseline_label] = (t_roll, roll_sharpe)

    if "turnover" in baseline_df.columns:
        tx, ty = _align_xy(baseline_x, baseline_df["turnover"].astype(float).to_numpy())
        series_turnover[args.baseline_label] = (tx, ty)
    if "cost_total_rate" in baseline_df.columns:
        cx, cy = _align_xy(baseline_x, baseline_df["cost_total_rate"].astype(float).to_numpy())
        series_cost[args.baseline_label] = (cx, cy)

    if baseline_weights is not None and baseline_weights.ndim == 2 and baseline_weights.shape[1] >= 1:
        w0 = baseline_weights[:, 0]
        w_risk = baseline_weights[:, 1:] if baseline_weights.shape[1] > 1 else np.zeros((baseline_weights.shape[0], 0))
        net_exp = w_risk.sum(axis=1) if w_risk.size else np.zeros_like(w0)
        gross_exp = np.abs(w_risk).sum(axis=1) if w_risk.size else np.zeros_like(w0)
        wx, w0 = _align_xy(baseline_x, w0)
        series_cash[args.baseline_label] = (wx, w0)
        nx, net_exp = _align_xy(baseline_x, net_exp)
        series_net[args.baseline_label] = (nx, net_exp)
        gx, gross_exp = _align_xy(baseline_x, gross_exp)
        series_gross[args.baseline_label] = (gx, gross_exp)

    _plot_multi_line(series_wealth, "Wealth", out_dir / "wealth.png", xlabel)
    _plot_multi_line(series_drawdown, "Drawdown", out_dir / "drawdown.png", xlabel)
    _plot_multi_hist(series_returns, "Daily return distribution", out_dir / "return_hist.png", bins=args.bins)
    _plot_multi_line(series_roll_vol, f"Rolling Volatility (window={args.rolling_window})", out_dir / "rolling_vol.png", xlabel)
    _plot_multi_line(series_roll_sharpe, f"Rolling Sharpe (window={args.rolling_window})", out_dir / "rolling_sharpe.png", xlabel)
    _plot_multi_line(series_turnover, "Turnover", out_dir / "turnover.png", xlabel)
    _plot_multi_line(series_cost, "Cost Total Rate", out_dir / "cost_total_rate.png", xlabel)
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

    if baseline_weights is not None and baseline_weights.ndim == 2 and baseline_weights.shape[1] > 1:
        fig, ax = plt.subplots(figsize=(9, 4))
        im = ax.imshow(baseline_weights[:, 1:].T, aspect="auto")
        ax.set_title("Equal-weight risky weights heatmap (asset x time)")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(out_dir / "weights_heatmap_equal.png")
        plt.close(fig)

    metrics_by_label = {
        args.agent_label: metrics,
        args.baseline_label: baseline_metrics,
    }
    _plot_metrics_table(metrics_by_label, out_dir / "metrics_table.png")


if __name__ == "__main__":
    main()
