"""Correctness-preserving constraint ablation runner.

This script keeps the current MDP/execution correctness fixes in place and
only toggles reward shaping, market-realism constraints, and PPO stabilizers.
It is intended to answer whether the newer constraints explain the gap between
the high-performing legacy runs and the current academically cleaner setup.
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


EPS = 1e-12


@dataclass(frozen=True)
class Variant:
    name: str
    description: str
    overrides: Dict[str, object]


VARIANTS: List[Variant] = [
    Variant(
        name="current_default",
        description="Current default configuration with correctness fixes, realism, reward shaping, and PPO stabilizers.",
        overrides={},
    ),
    Variant(
        name="no_extra_penalty",
        description="Disable drawdown/turnover shaping, liquidity cap, and impact cost while keeping corrected execution semantics.",
        overrides={
            "lambda_dd": 0.0,
            "lambda_turnover": 0.0,
            "adv_participation_limit": 0.0,
            "impact_k": 0.0,
        },
    ),
    Variant(
        name="legacy_exploration",
        description="Keep no-extra-penalty settings and restore the old high-exploration PPO behavior.",
        overrides={
            "lambda_dd": 0.0,
            "lambda_turnover": 0.0,
            "adv_participation_limit": 0.0,
            "impact_k": 0.0,
            "sigma_max": 1.0,
            "sigma_max_final": 1.0,
            "anneal_iters": 0,
            "target_kl": 0.0,
        },
    ),
    Variant(
        name="legacy_short_knobs",
        description="Keep legacy exploration and restore the old short-intensity lower bound and short target.",
        overrides={
            "lambda_dd": 0.0,
            "lambda_turnover": 0.0,
            "adv_participation_limit": 0.0,
            "impact_k": 0.0,
            "sigma_max": 1.0,
            "sigma_max_final": 1.0,
            "anneal_iters": 0,
            "target_kl": 0.0,
            "s_min_frac": 0.1,
            "short_target_frac": 0.1,
        },
    ),
]


CLI_NAMES = {
    "adv_participation_limit": "adv-participation-limit",
    "anneal_iters": "anneal-iters",
    "cost_scale": "cost-scale",
    "ent_coef": "ent-coef",
    "ent_coef_final": "ent-coef-final",
    "impact_alpha": "impact-alpha",
    "impact_k": "impact-k",
    "lambda_cash": "lambda-cash",
    "lambda_dd": "lambda-dd",
    "lambda_turnover": "lambda-turnover",
    "l_max": "l-max",
    "s_min_frac": "s-min-frac",
    "seed": "seed",
    "short_target_frac": "short-target-frac",
    "sigma_max": "sigma-max",
    "sigma_max_final": "sigma-max-final",
    "target_kl": "target-kl",
}


def _repo_entrypoint() -> Path:
    module_dir = Path(__file__).resolve().parent
    candidates = [
        module_dir / "run_fppo.py",
        module_dir.parent / "run_fppo.py",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Could not locate run_fppo.py next to the package or in its parent directory.")


def _as_cli_items(overrides: Dict[str, object]) -> List[str]:
    args: List[str] = []
    for key, value in overrides.items():
        cli_name = CLI_NAMES.get(key, key.replace("_", "-"))
        args.extend([f"--{cli_name}", str(value)])
    return args


def _run_variant(
    variant: Variant,
    run_dir: Path,
    common_args: Dict[str, object],
    dry_run: bool,
    skip_existing: bool,
) -> None:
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
    if values.empty:
        return default
    return float(values.mean())


def _last_window_mean(df: pd.DataFrame, column: str, window: int = 20, default: float = 0.0) -> float:
    if column not in df.columns or df.empty:
        return default
    values = pd.to_numeric(df[column], errors="coerce").dropna().tail(window)
    if values.empty:
        return default
    return float(values.mean())


def _summarize_variant(variant: Variant, run_dir: Path) -> Dict[str, object]:
    eval_path = run_dir / "eval.csv"
    logs_path = run_dir / "logs.csv"
    if not eval_path.exists():
        raise FileNotFoundError(f"Missing eval.csv for {variant.name}: {eval_path}")
    if not logs_path.exists():
        raise FileNotFoundError(f"Missing logs.csv for {variant.name}: {logs_path}")

    eval_df = pd.read_csv(eval_path)
    logs_df = pd.read_csv(logs_path)
    metrics = _load_json(run_dir / "eval_plots" / "eval_metrics.json")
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
        "mean_cost_eval": _safe_mean(eval_df, "cost_total_rate"),
        "mean_cash_eval": _safe_mean(eval_df, "w0"),
        "mean_S_real_eval": _safe_mean(eval_df, "S_real"),
        "last20_turnover_train": _last_window_mean(logs_df, "turnover_mean"),
        "last20_cost_train": _last_window_mean(logs_df, "cost_total_rate_mean"),
        "last20_cash_train": _last_window_mean(logs_df, "cash_mu_mean"),
        "last20_S_real_train": _last_window_mean(logs_df, "S_real_mu_mean"),
        "last20_sigma": _last_window_mean(logs_df, "sigma_stat"),
        "last20_approx_kl": _last_window_mean(logs_df, "approx_kl"),
        "last20_clip_fraction": _last_window_mean(logs_df, "clip_fraction"),
    }
    for key, value in variant.overrides.items():
        summary[f"override_{key}"] = value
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
    for label, df in runs:
        x, xlabel = _time_axis(df)
        ax.plot(x, _series(df, "wealth"), label=label)
    ax.set_title("Constraint Ablation: Wealth")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("wealth")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_turnover_cost(runs: Iterable[tuple[str, pd.DataFrame]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax_turn, ax_cost = axes
    for label, df in runs:
        x, xlabel = _time_axis(df)
        ax_turn.plot(x, _series(df, "turnover"), label=label, alpha=0.85)
        ax_cost.plot(x, np.cumsum(_series(df, "cost_total_rate")), label=label, alpha=0.85)

    ax_turn.set_title("L1 Turnover")
    ax_turn.set_xlabel(xlabel)
    ax_turn.set_ylabel("per-step L1 turnover")
    ax_cost.set_title("Cumulative Cost Rate")
    ax_cost.set_xlabel(xlabel)
    ax_cost.set_ylabel("cumulative cost rate")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _decision_note(summary_df: pd.DataFrame) -> str:
    if summary_df.empty:
        return "No completed variants were available for interpretation."

    by_variant = {row["variant"]: row for _, row in summary_df.iterrows()}
    base = by_variant.get("current_default")
    if base is None:
        return "current_default is missing, so the decision rules cannot be applied."

    base_wealth = float(base["final_wealth"])
    notes: List[str] = []
    for name, explanation in [
        ("no_extra_penalty", "reward/realism constraints likely explain a meaningful part of the drop"),
        ("legacy_exploration", "PPO exploration or KL/annealing stabilizers likely explain a meaningful part of the drop"),
        ("legacy_short_knobs", "legacy short controls may explain a meaningful part of the drop, but this needs careful seminar framing"),
    ]:
        row = by_variant.get(name)
        if row is None:
            continue
        gain = float(row["final_wealth"]) - base_wealth
        notes.append(f"- {name}: wealth gain vs current_default = {gain:.4f}; {explanation if gain > 0.05 else 'no large recovery relative to current_default'}.")

    if not notes:
        return "Only current_default completed; run the remaining variants before applying the decision rules."
    return "\n".join(notes)


def _write_manifest(out_dir: Path, args: argparse.Namespace, variants: List[Variant]) -> None:
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "purpose": "Correctness-preserving old-vs-new ablation.",
        "common_args": {
            "data_path": str(args.data_path),
            "seed": args.seed,
            "max_iters": args.max_iters,
            "rollout_len": args.rollout_len,
            "batch_envs": args.batch_envs,
            "device": args.device,
        },
        "variants": [
            {
                "name": v.name,
                "description": v.description,
                "overrides": v.overrides,
            }
            for v in variants
        ],
        "correctness_preserved": [
            "no-lookahead state construction",
            "GAE terminal masking",
            "PPO ratio/log-prob formulation",
            "wealth-scaled execution",
            "drifted current weights from shares/prices/wealth",
            "relative data path / side-effect-free package import",
        ],
    }
    (out_dir / "constraint_ablation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main(argv: List[str] | None = None) -> Dict[str, object]:
    parser = argparse.ArgumentParser(description="Run correctness-preserving FPPO constraint ablations")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--data-path", type=Path, default=Config.data_path)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--max-iters", type=int, default=Config.max_iters)
    parser.add_argument("--rollout-len", type=int, default=Config.rollout_len)
    parser.add_argument("--batch-envs", type=int, default=Config.batch_envs)
    parser.add_argument("--device", type=str, default=Config.device)
    parser.add_argument("--dry-run", action="store_true", help="Print commands and write manifest without launching training")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse variant dirs that already contain eval.csv and logs.csv")
    args = parser.parse_args(argv)

    out_dir = args.out_dir or Path("runs") / f"constraint_ablation_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_manifest(out_dir, args, VARIANTS)

    if not args.data_path.exists():
        raise FileNotFoundError(
            f"Data file not found: {args.data_path}. "
            "Pass --data-path /path/to/train.csv or set FPPO_DATA_PATH before running the ablation."
        )

    common_args = {
        "data-path": args.data_path,
        "seed": args.seed,
        "max-iters": args.max_iters,
        "rollout-len": args.rollout_len,
        "batch-envs": args.batch_envs,
        "device": args.device,
    }

    for variant in VARIANTS:
        _run_variant(variant, out_dir / variant.name, common_args, args.dry_run, args.skip_existing)

    if args.dry_run:
        print(f"Dry run complete. Manifest written to {out_dir / 'constraint_ablation_manifest.json'}", flush=True)
        return {"out_dir": str(out_dir), "dry_run": True}

    summaries = [_summarize_variant(variant, out_dir / variant.name) for variant in VARIANTS]
    summary_df = pd.DataFrame(summaries)
    summary_path = out_dir / "constraint_ablation_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    eval_runs = [(variant.name, pd.read_csv(out_dir / variant.name / "eval.csv")) for variant in VARIANTS]
    _plot_wealth(eval_runs, out_dir / "constraint_ablation_wealth.png")
    _plot_turnover_cost(eval_runs, out_dir / "constraint_ablation_turnover_cost.png")

    decision_note = _decision_note(summary_df)
    summary_json = {
        "out_dir": str(out_dir),
        "summary_csv": str(summary_path),
        "plots": [
            "constraint_ablation_wealth.png",
            "constraint_ablation_turnover_cost.png",
        ],
        "decision_note": decision_note,
    }
    (out_dir / "constraint_ablation_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    (out_dir / "constraint_ablation_decision_note.md").write_text(decision_note + "\n", encoding="utf-8")

    print(f"Constraint ablation written to {out_dir}", flush=True)
    print(decision_note, flush=True)
    return summary_json


if __name__ == "__main__":
    main()
