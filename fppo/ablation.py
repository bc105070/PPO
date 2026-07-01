"""
Cost-ablation plots for FPPO backtest artifacts.

This module compares two already-generated backtest directories, typically a
regular run with transaction costs and a no-cost run produced by
`python run_fppo.py --backtest --cost-scale 0`.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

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
METRIC_ORDER = [
    "final_wealth",
    "total_return",
    "sharpe",
    "max_drawdown",
    "annual_vol",
    "mean_turnover",
    "total_cost_rate",
    "mean_cost_total_rate",
]


def _load_eval(run_dir: Path) -> pd.DataFrame:
    path = run_dir / "eval.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing eval.csv at {path}")
    return pd.read_csv(path)


def _load_metrics(run_dir: Path) -> Dict[str, float]:
    path = run_dir / "eval_plots" / "eval_metrics.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing eval metrics at {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _time_axis(df: pd.DataFrame) -> Tuple[np.ndarray, str]:
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        if not ts.isna().all():
            return ts.to_numpy(), "time"
    return np.arange(len(df)), "step"


def _drawdown(wealth: np.ndarray) -> np.ndarray:
    if not wealth.size:
        return np.array([], dtype=float)
    wealth_with_initial = np.concatenate([[1.0], wealth])
    peak = np.maximum.accumulate(wealth_with_initial)[1:]
    return wealth / (peak + EPS) - 1.0


def _safe_series(df: pd.DataFrame, name: str) -> np.ndarray:
    if name not in df.columns:
        return np.zeros(len(df), dtype=float)
    return df[name].astype(float).to_numpy()


def _summarize_run(run_dir: Path, label: str) -> Dict[str, float | str]:
    df = _load_eval(run_dir)
    metrics = _load_metrics(run_dir)
    wealth = _safe_series(df, "wealth")
    cost = _safe_series(df, "cost_total_rate")
    turnover = _safe_series(df, "turnover")
    turnover_one_way = (
        _safe_series(df, "turnover_one_way")
        if "turnover_one_way" in df.columns
        else 0.5 * turnover
    )

    summary: Dict[str, float | str] = {
        "label": label,
        "run_dir": str(run_dir),
        "final_wealth": float(wealth[-1]) if wealth.size else 0.0,
        "mean_turnover": float(np.mean(turnover)) if turnover.size else 0.0,
        "total_turnover": float(np.sum(turnover)) if turnover.size else 0.0,
        "mean_turnover_one_way": (
            float(np.mean(turnover_one_way))
            if turnover_one_way.size
            else 0.0
        ),
        "total_turnover_one_way": (
            float(np.sum(turnover_one_way))
            if turnover_one_way.size
            else 0.0
        ),
        "mean_cost_total_rate": float(np.mean(cost)) if cost.size else 0.0,
        "total_cost_rate": float(np.sum(cost)) if cost.size else 0.0,
        "max_cost_total_rate": float(np.max(cost)) if cost.size else 0.0,
    }
    for key, value in metrics.items():
        summary[key] = float(value) if isinstance(value, (int, float)) else value
    return summary


def _plot_main_panel(
    runs: List[Tuple[str, pd.DataFrame]],
    out_path: Path,
    title: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=False)
    ax_wealth, ax_dd, ax_turn, ax_cost = axes.ravel()

    for label, df in runs:
        x, xlabel = _time_axis(df)
        wealth = _safe_series(df, "wealth")
        turnover = _safe_series(df, "turnover")
        cost = _safe_series(df, "cost_total_rate")

        ax_wealth.plot(x, wealth, label=label)
        ax_dd.plot(x, _drawdown(wealth), label=label)
        ax_turn.plot(x, turnover, label=label, alpha=0.8)
        ax_cost.plot(x, np.cumsum(cost), label=label)

    ax_wealth.set_title("Wealth")
    ax_dd.set_title("Drawdown")
    ax_turn.set_title("L1 Turnover")
    ax_cost.set_title("Cumulative Cost Rate")

    for ax in axes.ravel():
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_xlabel(xlabel)

    fig.suptitle(title)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_wealth_only(runs: List[Tuple[str, pd.DataFrame]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, df in runs:
        x, xlabel = _time_axis(df)
        ax.plot(x, _safe_series(df, "wealth"), label=label)
    ax.set_title("Wealth: With Costs vs No Costs")
    ax.set_xlabel(xlabel)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _format_metric(value: float | str) -> str:
    if isinstance(value, str):
        return value
    if not np.isfinite(value):
        return "nan"
    if abs(value) >= 100:
        return f"{value:.2f}"
    return f"{value:.4f}"


def _plot_metrics_table(summary_by_label: Dict[str, Dict[str, float | str]], out_path: Path) -> None:
    labels = list(summary_by_label.keys())
    rows = []
    for metric in METRIC_ORDER:
        row = [metric]
        for label in labels:
            row.append(_format_metric(summary_by_label[label].get(metric, 0.0)))
        rows.append(row)

    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=["Metric"] + labels, loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.25)
    ax.set_title("Cost Ablation Metrics")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main(argv: List[str] | None = None) -> Dict[str, object]:
    parser = argparse.ArgumentParser(description="Generate FPPO cost-ablation plots")
    parser.add_argument("--with-cost-dir", type=Path, required=True)
    parser.add_argument("--no-cost-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--with-cost-label", type=str, default="With Costs")
    parser.add_argument("--no-cost-label", type=str, default="No Costs")
    args = parser.parse_args(argv)

    out_dir = args.out_dir or (args.with_cost_dir / "ablation_plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = [
        (args.with_cost_label, _load_eval(args.with_cost_dir)),
        (args.no_cost_label, _load_eval(args.no_cost_dir)),
    ]
    summary_by_label = {
        args.with_cost_label: _summarize_run(args.with_cost_dir, args.with_cost_label),
        args.no_cost_label: _summarize_run(args.no_cost_dir, args.no_cost_label),
    }

    _plot_main_panel(runs, out_dir / "cost_ablation_panel.png", "Cost Ablation: Market Frictions Matter")
    _plot_wealth_only(runs, out_dir / "wealth_cost_ablation.png")
    _plot_metrics_table(summary_by_label, out_dir / "metrics_cost_ablation.png")

    summary_rows = [summary_by_label[label] for label in summary_by_label]
    pd.DataFrame(summary_rows).to_csv(out_dir / "cost_ablation_summary.csv", index=False)

    summary = {
        "with_cost_dir": str(args.with_cost_dir),
        "no_cost_dir": str(args.no_cost_dir),
        "out_dir": str(out_dir),
        "labels": list(summary_by_label.keys()),
        "plots": [
            "cost_ablation_panel.png",
            "wealth_cost_ablation.png",
            "metrics_cost_ablation.png",
        ],
        "summary": summary_by_label,
    }
    (out_dir / "cost_ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Cost-ablation plots written to {out_dir}")
    return summary


if __name__ == "__main__":
    main()
