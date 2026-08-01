"""Selection-focused ablations for FPPO.

This runner keeps the simulator, reward, and PPO update rule fixed, and only
tests whether a lightweight asset-selection head improves performance.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

from .config import Config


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


@dataclass(frozen=True)
class Variant:
    name: str
    description: str
    overrides: Dict[str, object]


VARIANTS: List[Variant] = [
    Variant(
        name="current_default",
        description="Current PPO default without explicit selection bias.",
        overrides={},
    ),
    Variant(
        name="selection_bias_only",
        description="Add a lightweight selection score to tilt long/short logits.",
        overrides={"selection_bias_scale": 0.5, "selection_topk": 0},
    ),
    Variant(
        name="selection_bias_topk5",
        description="Selection bias plus a top-5 long mask.",
        overrides={"selection_bias_scale": 0.5, "selection_topk": 5},
    ),
]


CLI_NAMES = {
    "anneal_iters": "anneal-iters",
    "batch_envs": "batch-envs",
    "data_path": "data-path",
    "max_iters": "max-iters",
    "rollout_len": "rollout-len",
    "selection_bias_scale": "selection-bias-scale",
    "selection_topk": "selection-topk",
    "sigma_max_final": "sigma-max-final",
    "target_kl": "target-kl",
}


def _repo_entrypoint() -> Path:
    module_dir = Path(__file__).resolve().parent
    candidates = [module_dir / "run_fppo.py", module_dir.parent / "run_fppo.py"]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Could not locate run_fppo.py.")


def _as_cli_items(overrides: Dict[str, object]) -> List[str]:
    args: List[str] = []
    for key, value in overrides.items():
        cli_name = CLI_NAMES.get(key, key.replace("_", "-"))
        args.extend([f"--{cli_name}", str(value)])
    return args


def _run_variant(variant: Variant, run_dir: Path, common_args: Dict[str, object], dry_run: bool, skip_existing: bool) -> None:
    if skip_existing and (run_dir / "eval.csv").exists() and (run_dir / "logs.csv").exists():
        print(f"[skip] {variant.name}: existing artifacts found at {run_dir}", flush=True)
        return

    overrides = dict(common_args)
    overrides.update(variant.overrides)
    cmd = [
        sys.executable,
        str(_repo_entrypoint()),
        "--run-dir",
        str(run_dir),
        *_as_cli_items(overrides),
    ]

    print(f"[run] {variant.name}", flush=True)
    print(" ".join(cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def _load_json(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _safe_mean(df: pd.DataFrame, column: str, default: float = 0.0) -> float:
    if column not in df.columns or df.empty:
        return default
    values = pd.to_numeric(df[column], errors="coerce").dropna()
    return float(values.mean()) if not values.empty else default


def _last_window_mean(df: pd.DataFrame, column: str, window: int = 20, default: float = 0.0) -> float:
    if column not in df.columns or df.empty:
        return default
    values = pd.to_numeric(df[column], errors="coerce").dropna().tail(window)
    return float(values.mean()) if not values.empty else default


def _summarize_variant(variant: Variant, run_dir: Path) -> Dict[str, object]:
    eval_df = pd.read_csv(run_dir / "eval.csv")
    logs_df = pd.read_csv(run_dir / "logs.csv")
    metrics = _load_json(run_dir / "eval_plots" / "eval_metrics.json")
    risk_parity = _load_json(run_dir / "risk_parity" / "eval_metrics.json")

    wealth = pd.to_numeric(eval_df.get("wealth", pd.Series(dtype=float)), errors="coerce").dropna()
    summary: Dict[str, object] = {
        "variant": variant.name,
        "description": variant.description,
        "run_dir": str(run_dir),
        "final_wealth": float(wealth.iloc[-1]) if not wealth.empty else 0.0,
        "total_return": float(metrics.get("total_return", 0.0)),
        "sharpe": float(metrics.get("sharpe", 0.0)),
        "max_drawdown": float(metrics.get("max_drawdown", 0.0)),
        "mean_turnover_eval": _safe_mean(eval_df, "turnover"),
        "mean_selection_ic_eval": _safe_mean(eval_df, "selection_ic"),
        "mean_topk_hit_rate_eval": _safe_mean(eval_df, "topk_hit_rate"),
        "mean_active_assets_eval": _safe_mean(eval_df, "active_assets"),
        "mean_long_score_dispersion_eval": _safe_mean(eval_df, "long_score_dispersion"),
        "last20_selection_ic_train": _last_window_mean(logs_df, "selection_ic_mean"),
        "last20_topk_hit_rate_train": _last_window_mean(logs_df, "topk_hit_rate_mean"),
        "last20_active_assets_train": _last_window_mean(logs_df, "active_assets_mean"),
        "last20_long_score_dispersion_train": _last_window_mean(logs_df, "long_score_dispersion_mean"),
        "last20_turnover_train": _last_window_mean(logs_df, "turnover_mu_mean"),
        "last20_approx_kl": _last_window_mean(logs_df, "approx_kl"),
        "risk_parity_total_return": float(risk_parity.get("total_return", 0.0)),
        "risk_parity_sharpe": float(risk_parity.get("sharpe", 0.0)),
    }
    summary.update({f"override_{k}": v for k, v in variant.overrides.items()})
    return summary


def _time_axis(df: pd.DataFrame) -> tuple[np.ndarray, str]:
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        if not ts.isna().all():
            return ts.to_numpy(), "time"
    return np.arange(len(df)), "step"


def _series(df: pd.DataFrame, column: str) -> np.ndarray:
    if column not in df.columns:
        return np.zeros(len(df), dtype=float)
    return pd.to_numeric(df[column], errors="coerce").fillna(0.0).to_numpy(dtype=float)


def _plot_wealth(runs: Iterable[tuple[str, pd.DataFrame]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    xlabel = "step"
    for label, df in runs:
        x, xlabel = _time_axis(df)
        ax.plot(x, _series(df, "wealth"), label=label)
    ax.set_title("Selection Ablation: Wealth")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("wealth")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_selection_metrics(runs: Iterable[tuple[str, pd.DataFrame]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=False)
    xlabel = "step"
    for label, df in runs:
        x, xlabel = _time_axis(df)
        axes[0].plot(x, _series(df, "selection_ic"), label=label)
        axes[1].plot(x, _series(df, "topk_hit_rate"), label=label)
    axes[0].set_title("Selection IC")
    axes[1].set_title("Top-k Hit Rate")
    for ax in axes:
        ax.set_xlabel(xlabel)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run asset-selection ablations for FPPO.")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/selection_ablation_main"))
    parser.add_argument("--data-path", type=Path, default=Config.data_path)
    parser.add_argument("--max-iters", type=int, default=Config.max_iters)
    parser.add_argument("--rollout-len", type=int, default=Config.rollout_len)
    parser.add_argument("--batch-envs", type=int, default=Config.batch_envs)
    parser.add_argument("--sigma-max-final", type=float, default=Config.sigma_max_final)
    parser.add_argument("--target-kl", type=float, default=Config.target_kl)
    parser.add_argument("--anneal-iters", type=int, default=Config.anneal_iters)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    common_args = {
        "data_path": args.data_path,
        "max_iters": args.max_iters,
        "rollout_len": args.rollout_len,
        "batch_envs": args.batch_envs,
        "sigma_max_final": args.sigma_max_final,
        "target_kl": args.target_kl,
        "anneal_iters": args.anneal_iters,
    }

    manifest = {
        "variants": [{"name": v.name, "description": v.description, "overrides": v.overrides} for v in VARIANTS],
        "common_args": {k: str(v) if isinstance(v, Path) else v for k, v in common_args.items()},
    }
    (args.out_dir / "selection_ablation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    for variant in VARIANTS:
        _run_variant(variant, args.out_dir / variant.name, common_args, args.dry_run, args.skip_existing)

    if args.dry_run:
        return

    rows = [_summarize_variant(variant, args.out_dir / variant.name) for variant in VARIANTS]
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(args.out_dir / "selection_ablation_summary.csv", index=False)
    (args.out_dir / "selection_ablation_summary.json").write_text(summary_df.to_json(orient="records", indent=2), encoding="utf-8")

    runs = [(variant.name, pd.read_csv(args.out_dir / variant.name / "eval.csv")) for variant in VARIANTS]
    _plot_wealth(runs, args.out_dir / "selection_ablation_wealth.png")
    _plot_selection_metrics(runs, args.out_dir / "selection_ablation_selection_metrics.png")

    print(f"Selection ablation summary written to {args.out_dir / 'selection_ablation_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
