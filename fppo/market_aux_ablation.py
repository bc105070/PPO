"""Diagnose whether M3 fails because of auxiliary-loss scale or target choice.

The runner keeps the scorer, simulator, PPO implementation, data split, and
training protocol fixed. It only changes the training-only PatchTST auxiliary
loss coefficients, so a result can be attributed to the market-state
supervision rather than to a new policy or execution rule.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List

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


@dataclass(frozen=True)
class Variant:
    name: str
    description: str
    overrides: Dict[str, object]


VARIANTS: List[Variant] = [
    Variant(
        name="m3_half_loss",
        description="Halve all M3 auxiliary coefficients to test representation-policy interference.",
        overrides={
            "market_aux_return_coef": 0.01,
            "market_aux_vol_coef": 0.025,
            "market_aux_corr_coef": 0.01,
        },
    ),
    Variant(
        name="m3_return_only",
        description="Keep only the forward market-return target.",
        overrides={
            "market_aux_return_coef": 0.02,
            "market_aux_vol_coef": 0.0,
            "market_aux_corr_coef": 0.0,
        },
    ),
    Variant(
        name="m3_vol_corr_only",
        description="Keep only volatility and correlation regime targets.",
        overrides={
            "market_aux_return_coef": 0.0,
            "market_aux_vol_coef": 0.05,
            "market_aux_corr_coef": 0.02,
        },
    ),
]


def _repo_entrypoint() -> Path:
    entrypoint = Path(__file__).resolve().parent / "run_fppo.py"
    if not entrypoint.exists():
        raise FileNotFoundError(f"Could not locate {entrypoint}")
    return entrypoint


def _as_cli_items(overrides: Dict[str, object]) -> List[str]:
    args: List[str] = []
    for key, value in overrides.items():
        flag = f"--{key.replace('_', '-')}"
        if isinstance(value, bool):
            if value:
                args.append(flag)
            continue
        args.extend([flag, str(value)])
    return args


def _load_json(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_mean(df: pd.DataFrame, column: str, default: float = 0.0) -> float:
    if column not in df.columns or df.empty:
        return default
    values = pd.to_numeric(df[column], errors="coerce").dropna()
    return float(values.mean()) if not values.empty else default


def _last_mean(df: pd.DataFrame, column: str, window: int = 20, default: float = 0.0) -> float:
    if column not in df.columns or df.empty:
        return default
    values = pd.to_numeric(df[column], errors="coerce").dropna().tail(window)
    return float(values.mean()) if not values.empty else default


def summarize_run(run_dir: Path, name: str, description: str, overrides: Dict[str, object]) -> Dict[str, object]:
    eval_df = pd.read_csv(run_dir / "eval.csv")
    logs_df = pd.read_csv(run_dir / "logs.csv")
    metrics = _load_json(run_dir / "eval_plots" / "eval_metrics.json")
    wealth = pd.to_numeric(eval_df.get("wealth", pd.Series(dtype=float)), errors="coerce").dropna()
    row: Dict[str, object] = {
        "variant": name,
        "description": description,
        "run_dir": str(run_dir),
        "final_wealth": float(wealth.iloc[-1]) if not wealth.empty else 0.0,
        "total_return": float(metrics.get("total_return", 0.0)),
        "sharpe": float(metrics.get("sharpe", 0.0)),
        "max_drawdown": float(metrics.get("max_drawdown", 0.0)),
        "annual_vol": float(metrics.get("annual_vol", 0.0)),
        "mean_turnover_eval": _safe_mean(eval_df, "turnover"),
        "mean_cost_eval": _safe_mean(eval_df, "cost_total_rate"),
        "mean_aux_loss": _safe_mean(logs_df, "market_aux_loss"),
        "last20_aux_loss": _last_mean(logs_df, "market_aux_loss"),
        "last20_aux_return_loss": _last_mean(logs_df, "market_aux_return_loss"),
        "last20_aux_vol_loss": _last_mean(logs_df, "market_aux_vol_loss"),
        "last20_aux_corr_loss": _last_mean(logs_df, "market_aux_corr_loss"),
        "last20_aux_valid_frac": _last_mean(logs_df, "market_aux_valid_frac"),
        "last20_approx_kl": _last_mean(logs_df, "approx_kl"),
        "last20_clip_fraction": _last_mean(logs_df, "clip_fraction"),
        "last20_value_explained_var": _last_mean(logs_df, "value_explained_var"),
    }
    for key, value in overrides.items():
        row[f"override_{key}"] = value
    return row


def _time_axis(df: pd.DataFrame) -> tuple[np.ndarray, str]:
    if "timestamp" in df.columns:
        timestamps = pd.to_datetime(df["timestamp"], errors="coerce")
        if not timestamps.isna().all():
            return timestamps.to_numpy(), "time"
    return np.arange(len(df)), "step"


def _series(df: pd.DataFrame, column: str) -> np.ndarray:
    if column not in df.columns:
        return np.zeros(len(df), dtype=float)
    return pd.to_numeric(df[column], errors="coerce").fillna(0.0).to_numpy(dtype=float)


def _drawdown(wealth: np.ndarray) -> np.ndarray:
    if wealth.size == 0:
        return np.array([], dtype=float)
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    return wealth / (peak + EPS) - 1.0


def _plot_diagnostics(run_items: Iterable[tuple[str, pd.DataFrame]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for label, df in run_items:
        x, xlabel = _time_axis(df)
        wealth = _series(df, "wealth")
        axes[0].plot(x, wealth, label=label)
        axes[1].plot(x, _series(df, "turnover"), label=label)
        axes[2].plot(x, _drawdown(wealth), label=label)
    axes[0].set_title("Wealth")
    axes[1].set_title("Turnover")
    axes[2].set_title("Drawdown")
    axes[0].set_ylabel("wealth")
    axes[1].set_ylabel("L1 turnover")
    axes[2].set_ylabel("drawdown")
    for axis in axes:
        axis.set_xlabel(xlabel)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=7)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_aux_loss(run_dirs: Dict[str, Path], out_path: Path) -> None:
    fig, axis = plt.subplots(figsize=(9, 4.5))
    for name, run_dir in run_dirs.items():
        logs = pd.read_csv(run_dir / "logs.csv")
        if "market_aux_loss" in logs:
            axis.plot(logs["iter"], logs["market_aux_loss"], label=name)
    axis.set_title("Market Auxiliary Loss")
    axis.set_xlabel("training iteration")
    axis.set_ylabel("weighted auxiliary loss")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _decision_note(summary: pd.DataFrame, reference: Dict[str, object]) -> str:
    ref_return = float(reference["total_return"])
    ref_sharpe = float(reference["sharpe"])
    lines = [
        "The reference is the completed M3 default run with seed 42.",
        f"Reference M3: return={ref_return:.5f}, Sharpe={ref_sharpe:.5f}.",
    ]
    for _, row in summary.iterrows():
        return_gap = float(row["total_return"]) - ref_return
        sharpe_gap = float(row["sharpe"]) - ref_sharpe
        lines.append(
            f"- {row['variant']}: return={float(row['total_return']):.5f} "
            f"({return_gap:+.5f}), Sharpe={float(row['sharpe']):.5f} "
            f"({sharpe_gap:+.5f}), turnover={float(row['mean_turnover_eval']):.5f}."
        )
    lines.append(
        "Do not promote a variant from this one-seed diagnostic alone. A variant "
        "is only a candidate if it improves Sharpe without a material return or "
        "drawdown cost, then it must be rerun with matched seeds 43 and 44."
    )
    return "\n".join(lines) + "\n"


def main(argv: List[str] | None = None) -> Dict[str, object]:
    parser = argparse.ArgumentParser(description="Run M3 auxiliary-target diagnostics")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/market_aux_diagnostic"))
    parser.add_argument("--reference-run", type=Path, default=Path("runs/patchtst_market_encoder_m3/seed42"))
    parser.add_argument("--data-path", type=Path, default=Path("data/market_2015_2025/train.csv"))
    parser.add_argument("--test-data-path", type=Path, default=Path("runs/scorer_ordered_p1_fixed/development_with_context.csv"))
    parser.add_argument("--selection-score-path", type=Path, default=Path("data/ppo_selection_scores.npz"))
    parser.add_argument("--selection-score-key", default="ridge75_tcn25")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-iters", type=int, default=200)
    parser.add_argument("--rollout-len", type=int, default=128)
    parser.add_argument("--batch-envs", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--variants", default=None, help="Comma-separated diagnostic variant names")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    known = {variant.name: variant for variant in VARIANTS}
    names = [name.strip() for name in args.variants.split(",")] if args.variants else list(known)
    unknown = sorted(set(names) - set(known))
    if unknown:
        raise ValueError(f"Unknown variants: {unknown}")
    variants = [known[name] for name in names]
    if not args.reference_run.exists():
        raise FileNotFoundError(f"Reference run not found: {args.reference_run}")
    for path in (args.data_path, args.test_data_path, args.selection_score_path):
        if not path.exists():
            raise FileNotFoundError(f"Required path not found: {path}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    common = {
        "data-path": args.data_path,
        "test-data-path": args.test_data_path,
        "selection-score-path": args.selection_score_path,
        "selection-score-lag": 1,
        "max-iters": args.max_iters,
        "rollout-len": args.rollout_len,
        "batch-envs": args.batch_envs,
        "seed": args.seed,
        "selection-score-mode": "external",
        "selection-score-key": args.selection_score_key,
        "selection-bias-scale": 0.5,
        "selection-topk": 0,
        "market-window-norm": "per_window",
        "market-aux-enabled": True,
        "device": args.device,
    }
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "purpose": "Diagnose M3 auxiliary loss scale and target choice without changing scorer, simulator, or PPO.",
        "reference_run": str(args.reference_run),
        "common_args": {key: str(value) for key, value in common.items()},
        "variants": [
            {"name": variant.name, "description": variant.description, "overrides": variant.overrides}
            for variant in variants
        ],
        "fixed_assumptions": [
            "frozen ridge75_tcn25 scorer and lag-1 score bundle",
            "per-window normalization remains enabled for every diagnostic",
            "simulator, reward, PPO objective, and deterministic evaluation remain unchanged",
            "2024 development period is used for this diagnostic; no 2025 test selection",
        ],
    }
    (args.out_dir / "market_aux_diagnostic_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if not args.dry_run:
        for variant in variants:
            run_dir = args.out_dir / variant.name
            if args.skip_existing and (run_dir / "eval.csv").exists() and (run_dir / "logs.csv").exists():
                print(f"[skip] {variant.name}: {run_dir}", flush=True)
                continue
            overrides = dict(common)
            overrides.update(variant.overrides)
            cmd = [sys.executable, str(_repo_entrypoint()), "--run-dir", str(run_dir), *_as_cli_items(overrides)]
            print("[run] " + " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)

    if args.dry_run:
        print(f"Dry run complete. Manifest written to {args.out_dir}", flush=True)
        return {"out_dir": str(args.out_dir), "dry_run": True}

    reference = summarize_run(args.reference_run, "m3_default_seed42", "Completed M3 default reference.", {})
    summaries = [
        summarize_run(args.out_dir / variant.name, variant.name, variant.description, variant.overrides)
        for variant in variants
    ]
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(args.out_dir / "market_aux_diagnostic_summary.csv", index=False)
    run_items = [("m3_default_seed42", pd.read_csv(args.reference_run / "eval.csv"))]
    run_items.extend((variant.name, pd.read_csv(args.out_dir / variant.name / "eval.csv")) for variant in variants)
    _plot_diagnostics(run_items, args.out_dir / "market_aux_diagnostic.png")
    loss_dirs = {"m3_default_seed42": args.reference_run}
    loss_dirs.update({variant.name: args.out_dir / variant.name for variant in variants})
    _plot_aux_loss(loss_dirs, args.out_dir / "market_aux_loss.png")
    note = _decision_note(summary_df, reference)
    (args.out_dir / "market_aux_diagnostic_decision.md").write_text(note, encoding="utf-8")
    print(note, flush=True)
    return {"out_dir": str(args.out_dir), "summary": str(args.out_dir / "market_aux_diagnostic_summary.csv")}


if __name__ == "__main__":
    main()
