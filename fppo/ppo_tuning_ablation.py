"""Small PPO tuning ablations for FPPO.

This runner keeps the simulator, reward formula, and PPO implementation fixed.
It only varies existing CLI-exposed hyperparameters so we can decide whether the
next step should be another code change or a more substantial modeling idea.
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
from .evaluation_protocol import write_split_with_history_context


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
        name="mean_pooling",
        description="Retrained PatchTST control with the existing mean pooling.",
        overrides={"patch_pooling": "mean"},
    ),
    Variant(
        name="attention_pooling",
        description="PatchTST learned attention pooling; initialized as exact mean pooling.",
        overrides={"patch_pooling": "attention"},
    ),
    Variant(
        name="relaxed_default",
        description="Current relaxed PPO default used as the tuning reference.",
        overrides={},
    ),
    Variant(
        name="sigma_final_035",
        description="Lower final policy sigma to test whether exploration/noise remains too high.",
        overrides={"sigma_max_final": 0.35},
    ),
    Variant(
        name="sigma_final_050",
        description="Intermediate final policy sigma between the relaxed default and the low-noise variant.",
        overrides={"sigma_max_final": 0.50},
    ),
    Variant(
        name="turnover_0006",
        description="Moderately stronger turnover penalty.",
        overrides={"lambda_turnover": 0.0006},
    ),
    Variant(
        name="turnover_001",
        description="Stronger turnover penalty.",
        overrides={"lambda_turnover": 0.001},
    ),
    Variant(
        name="long_only_relaxed",
        description="Long-only action space under the relaxed PPO defaults.",
        overrides={"l_max": 1.0},
    ),
]


CLI_NAMES = {
    "anneal_iters": "anneal-iters",
    "batch_envs": "batch-envs",
    "data_path": "data-path",
    "test_data_path": "test-data-path",
    "lambda_turnover": "lambda-turnover",
    "l_max": "l-max",
    "max_iters": "max-iters",
    "patch_pooling": "patch-pooling",
    "rollout_len": "rollout-len",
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
    return float(values.mean()) if not values.empty else default


def _last_window_mean(df: pd.DataFrame, column: str, window: int = 20, default: float = 0.0) -> float:
    if column not in df.columns or df.empty:
        return default
    values = pd.to_numeric(df[column], errors="coerce").dropna().tail(window)
    return float(values.mean()) if not values.empty else default


def _baseline_metrics(run_dir: Path, label: str) -> Dict[str, float]:
    metrics = _load_json(run_dir / label / "eval_metrics.json")
    return {
        f"{label}_total_return": float(metrics.get("total_return", 0.0)),
        f"{label}_sharpe": float(metrics.get("sharpe", 0.0)),
        f"{label}_max_drawdown": float(metrics.get("max_drawdown", 0.0)),
    }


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
        "mean_turnover_one_way_eval": (
            _safe_mean(eval_df, "turnover_one_way")
            if "turnover_one_way" in eval_df.columns
            else 0.5 * _safe_mean(eval_df, "turnover")
        ),
        "mean_cost_eval": _safe_mean(eval_df, "cost_total_rate"),
        "mean_cash_eval": _safe_mean(eval_df, "w0"),
        "mean_S_real_eval": _safe_mean(eval_df, "S_real"),
        "last20_turnover_train": _last_window_mean(logs_df, "turnover_mu_mean"),
        "last20_sigma": _last_window_mean(logs_df, "sigma_stat"),
        "last20_approx_kl": _last_window_mean(logs_df, "approx_kl"),
        "last20_clip_fraction": _last_window_mean(logs_df, "clip_fraction"),
        "last20_value_explained_var": _last_window_mean(logs_df, "value_explained_var"),
        "last20_reward_env_mu": _last_window_mean(logs_df, "reward_env_mu_mean"),
        "last20_log_term_mu": _last_window_mean(logs_df, "log_term_mu_mean"),
        "last20_pen_turnover_mu": _last_window_mean(logs_df, "pen_turnover_mu_mean"),
        "last20_pen_dd_mu": _last_window_mean(logs_df, "pen_dd_mu_mean"),
    }
    summary.update(_baseline_metrics(run_dir, "risk_parity"))
    summary.update(_baseline_metrics(run_dir, "buy_and_hold"))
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


def _drawdown(wealth: np.ndarray) -> np.ndarray:
    if wealth.size == 0:
        return np.array([], dtype=float)
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    return wealth / (peak + EPS) - 1.0


def _plot_wealth(runs: Iterable[tuple[str, pd.DataFrame]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for label, df in runs:
        x, xlabel = _time_axis(df)
        ax.plot(x, _series(df, "wealth"), label=label)
    ax.set_title("PPO Tuning Ablation: Wealth")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("wealth")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_turnover_drawdown(runs: Iterable[tuple[str, pd.DataFrame]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax_turn, ax_dd = axes
    for label, df in runs:
        x, xlabel = _time_axis(df)
        wealth = _series(df, "wealth")
        ax_turn.plot(x, _series(df, "turnover"), label=label, alpha=0.85)
        ax_dd.plot(x, _drawdown(wealth), label=label, alpha=0.85)

    ax_turn.set_title("L1 Turnover")
    ax_turn.set_xlabel(xlabel)
    ax_turn.set_ylabel("per-step L1 turnover")
    ax_dd.set_title("Drawdown")
    ax_dd.set_xlabel(xlabel)
    ax_dd.set_ylabel("drawdown")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _decision_note(summary_df: pd.DataFrame) -> str:
    if summary_df.empty:
        return "No completed variants were available for interpretation."

    control_name = (
        "relaxed_default"
        if "relaxed_default" in set(summary_df["variant"])
        else "mean_pooling"
        if "mean_pooling" in set(summary_df["variant"])
        else None
    )
    if control_name is None:
        return "No named control variant is present, so decision rules cannot be applied."

    base = summary_df.loc[summary_df["variant"] == control_name].iloc[0]
    best_sharpe = summary_df.sort_values("sharpe", ascending=False).iloc[0]
    best_return = summary_df.sort_values("total_return", ascending=False).iloc[0]
    risk_parity_sharpe = float(base.get("risk_parity_sharpe", 0.0))

    lines = [
        f"- Best Sharpe: {best_sharpe['variant']} ({float(best_sharpe['sharpe']):.4f}).",
        f"- Best return: {best_return['variant']} ({float(best_return['total_return']):.4f}).",
        f"- {control_name} Sharpe: {float(base['sharpe']):.4f}; Risk Parity Sharpe: {risk_parity_sharpe:.4f}.",
    ]

    if float(best_sharpe["sharpe"]) > float(base["sharpe"]) and float(best_sharpe["total_return"]) >= float(base["total_return"]) - 0.03:
        lines.append("- Decision hint: consider promoting the best-Sharpe variant to the PPO control.")
    elif float(base["sharpe"]) >= float(best_sharpe["sharpe"]) - 1e-12:
        lines.append(f"- Decision hint: keep {control_name} and reject the tested alternative.")
    else:
        lines.append("- Decision hint: inspect the tradeoff before changing defaults; the Sharpe gain may be paid for by return loss.")

    long_only = summary_df.loc[summary_df["variant"] == "long_only_relaxed"]
    if not long_only.empty:
        long_only_row = long_only.iloc[0]
        sharpe_gap = float(long_only_row["sharpe"]) - float(base["sharpe"])
        lines.append(f"- Long-only Sharpe gap vs relaxed_default: {sharpe_gap:.4f}.")

    return "\n".join(lines)


def _write_manifest(
    out_dir: Path,
    args: argparse.Namespace,
    variants: List[Variant],
    context: Dict[str, object],
) -> None:
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "purpose": "PPO tuning ablation after relaxed exploration improved performance.",
        "common_args": {
            "data_path": str(args.data_path),
            "development_split_path": str(args.test_data_path),
            "development_context_path": str(context["context_path"]),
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
        "fixed_assumptions": [
            "simulator correctness is not changed",
            "PPO objective and reward formula are not changed",
            "forced short target remains disabled unless a variant explicitly changes it",
            "pre-development rows are feature context only and are not scored",
        ],
        "development_context": context,
    }
    (out_dir / "ppo_tuning_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main(argv: List[str] | None = None) -> Dict[str, object]:
    parser = argparse.ArgumentParser(description="Run FPPO PPO tuning ablations")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--data-path", type=Path, default=Config.data_path)
    parser.add_argument("--test-data-path", type=Path, required=True)
    parser.add_argument("--master-data-path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--max-iters", type=int, default=Config.max_iters)
    parser.add_argument("--rollout-len", type=int, default=Config.rollout_len)
    parser.add_argument("--batch-envs", type=int, default=Config.batch_envs)
    parser.add_argument("--device", type=str, default=Config.device)
    parser.add_argument(
        "--variants",
        default=None,
        help="Optional comma-separated subset of named variants.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands and write manifest without launching training")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse variant dirs that already contain eval.csv and logs.csv")
    args = parser.parse_args(argv)

    if args.variants is None:
        selected_variants = VARIANTS
    else:
        selected_names = [name.strip() for name in args.variants.split(",") if name.strip()]
        known = {variant.name: variant for variant in VARIANTS}
        unknown = sorted(set(selected_names) - set(known))
        if unknown:
            raise ValueError(f"Unknown PPO tuning variants: {unknown}")
        if not selected_names:
            raise ValueError("At least one PPO tuning variant must be selected.")
        selected_variants = [known[name] for name in selected_names]

    out_dir = args.out_dir or Path("runs") / f"ppo_tuning_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.data_path.exists():
        raise FileNotFoundError(
            f"Data file not found: {args.data_path}. "
            "Pass --data-path /path/to/train.csv or set FPPO_DATA_PATH before running the ablation."
        )
    if not args.test_data_path.exists():
        raise FileNotFoundError(
            f"Development data file not found: {args.test_data_path}."
        )
    if args.data_path.resolve() == args.test_data_path.resolve():
        raise ValueError("Training and development data paths must be different.")
    master_data_path = args.master_data_path or args.data_path.parent / "all_data.csv"
    if not master_data_path.exists():
        raise FileNotFoundError(f"Master data file not found: {master_data_path}")
    context = write_split_with_history_context(
        master_data_path,
        args.test_data_path,
        out_dir / "development_with_context.csv",
        history_rows=Config.win_len,
    )
    _write_manifest(out_dir, args, selected_variants, context)

    common_args = {
        "data-path": args.data_path,
        "test-data-path": Path(str(context["context_path"])),
        "seed": args.seed,
        "max-iters": args.max_iters,
        "rollout-len": args.rollout_len,
        "batch-envs": args.batch_envs,
        "device": args.device,
    }

    for variant in selected_variants:
        _run_variant(variant, out_dir / variant.name, common_args, args.dry_run, args.skip_existing)

    if args.dry_run:
        print(f"Dry run complete. Manifest written to {out_dir / 'ppo_tuning_manifest.json'}", flush=True)
        return {"out_dir": str(out_dir), "dry_run": True}

    summaries = [
        _summarize_variant(variant, out_dir / variant.name)
        for variant in selected_variants
    ]
    summary_df = pd.DataFrame(summaries)
    summary_path = out_dir / "ppo_tuning_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    eval_runs = [
        (variant.name, pd.read_csv(out_dir / variant.name / "eval.csv"))
        for variant in selected_variants
    ]
    _plot_wealth(eval_runs, out_dir / "ppo_tuning_wealth.png")
    _plot_turnover_drawdown(eval_runs, out_dir / "ppo_tuning_turnover_drawdown.png")

    decision_note = _decision_note(summary_df)
    summary_json = {
        "out_dir": str(out_dir),
        "summary_csv": str(summary_path),
        "plots": [
            "ppo_tuning_wealth.png",
            "ppo_tuning_turnover_drawdown.png",
        ],
        "decision_note": decision_note,
    }
    (out_dir / "ppo_tuning_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    (out_dir / "ppo_tuning_decision_note.md").write_text(decision_note + "\n", encoding="utf-8")

    print(f"PPO tuning ablation written to {out_dir}", flush=True)
    print(decision_note, flush=True)
    return summary_json


if __name__ == "__main__":
    main()
