"""Run leakage-safe expanding-window, multi-seed PPO evaluations.

Each fold trains the supervised scorer using only pre-test information, then
trains several PPO seeds with that frozen scorer and evaluates the next year.
The runner intentionally does not change the project default configuration.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    from .config import Config
    from .evaluation_protocol import write_split_with_history_context
    from .uncertainty_analysis import circular_block_bootstrap, wealth_to_returns
except ImportError:
    from config import Config
    from evaluation_protocol import write_split_with_history_context
    from uncertainty_analysis import circular_block_bootstrap, wealth_to_returns


DEFAULT_FOLDS = (2021, 2022, 2023, 2024, 2025)
DEFAULT_PPO_SEEDS = (42, 43, 44)
DEFAULT_SCORER_SEED = 42
SCORER_LABEL_HORIZON = 5


@dataclass(frozen=True)
class FoldPaths:
    year: int
    root: Path
    source_dir: Path
    ppo_train_path: Path
    test_context_path: Path
    scorer_scores_path: Path


def _date_mask(frame: pd.DataFrame, start: str, end: str) -> pd.Series:
    dates = pd.to_datetime(frame["timestamp"], errors="raise")
    return (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))


def build_fold_frames(
    master: pd.DataFrame,
    test_year: int,
    *,
    label_horizon: int = SCORER_LABEL_HORIZON,
) -> dict[str, pd.DataFrame]:
    """Create policy and scorer splits without crossing scorer-label boundaries."""
    if test_year < 2017:
        raise ValueError("A test year needs at least two prior calendar years.")
    if label_horizon < 1:
        raise ValueError("label_horizon must be positive.")

    frame = master.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
    frame = frame.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    test = frame.loc[_date_mask(frame, f"{test_year}-01-01", f"{test_year}-12-31")].copy()
    policy_train = frame.loc[frame["timestamp"] < pd.Timestamp(f"{test_year}-01-01")].copy()
    scorer_train_full = frame.loc[
        _date_mask(frame, frame["timestamp"].iloc[0].strftime("%Y-%m-%d"), f"{test_year - 2}-12-31")
    ].copy()
    scorer_valid_full = frame.loc[
        _date_mask(frame, f"{test_year - 1}-01-01", f"{test_year - 1}-12-31")
    ].copy()
    if len(scorer_train_full) <= label_horizon or len(scorer_valid_full) <= label_horizon:
        raise ValueError(f"Insufficient scorer rows before {test_year}.")

    # Remove rows whose forward labels would cross a later split boundary. This
    # embargo means model selection cannot inspect returns from the next period.
    scorer_train = scorer_train_full.iloc[:-label_horizon].copy()
    scorer_valid = scorer_valid_full.iloc[:-label_horizon].copy()
    required = {
        "policy_train": policy_train,
        "scorer_train": scorer_train,
        "scorer_valid": scorer_valid,
        "scorer_test": test,
        "master_through_test": frame.loc[frame["timestamp"] <= test["timestamp"].iloc[-1]].copy(),
    }
    for name, split in required.items():
        if split.empty:
            raise ValueError(f"Fold {test_year} produced an empty {name} split.")
        split["timestamp"] = split["timestamp"].dt.strftime("%Y-%m-%d")
    return required


def _write_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _project_root() -> Path:
    return Path(__file__).resolve().parent


def _run_module(module: str, args: Iterable[object], *, project_root: Path) -> None:
    command = [sys.executable, "-m", module, *[str(value) for value in args]]
    print("[run]", " ".join(command), flush=True)
    cache_root = project_root / ".cache" / "walk_forward"
    matplotlib_cache = cache_root / "matplotlib"
    xdg_cache = cache_root / "xdg"
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    xdg_cache.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["MPLCONFIGDIR"] = str(matplotlib_cache)
    environment["XDG_CACHE_HOME"] = str(xdg_cache)
    subprocess.run(command, cwd=project_root.parent, check=True, env=environment)


def _run_script(script: str, args: Iterable[object], *, project_root: Path) -> None:
    command = [sys.executable, str(project_root / script), *[str(value) for value in args]]
    print("[run]", " ".join(command), flush=True)
    subprocess.run(command, cwd=project_root, check=True)


def prepare_fold(
    master_path: Path,
    ticker_mapping_path: Path,
    out_dir: Path,
    test_year: int,
) -> FoldPaths:
    """Materialize one expanding training fold and its context-preserving test set."""
    master = pd.read_csv(master_path)
    frames = build_fold_frames(master, test_year)
    fold_root = out_dir / f"fold_{test_year}"
    source_dir = fold_root / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    _write_frame(frames["master_through_test"], source_dir / "all_data.csv")
    _write_frame(frames["scorer_train"], source_dir / "train.csv")
    _write_frame(frames["scorer_valid"], source_dir / "valid.csv")
    _write_frame(frames["scorer_test"], source_dir / "test.csv")
    shutil.copy2(ticker_mapping_path, source_dir / "ticker_mapping.json")

    ppo_train_path = fold_root / "ppo_train.csv"
    _write_frame(frames["policy_train"], ppo_train_path)
    test_path = fold_root / "ppo_test.csv"
    _write_frame(frames["scorer_test"], test_path)
    # Include only trailing lookback rows needed to build the first test state;
    # metrics remain restricted to the actual test dates.
    context = write_split_with_history_context(
        source_dir / "all_data.csv",
        test_path,
        fold_root / "ppo_test_with_context.csv",
        history_rows=Config.win_len,
    )
    manifest = {
        "test_year": test_year,
        "scorer_train_end": frames["scorer_train"]["timestamp"].iloc[-1],
        "scorer_validation_end": frames["scorer_valid"]["timestamp"].iloc[-1],
        "scorer_label_embargo_rows": SCORER_LABEL_HORIZON,
        "policy_train_end": frames["policy_train"]["timestamp"].iloc[-1],
        "test_start": frames["scorer_test"]["timestamp"].iloc[0],
        "test_end": frames["scorer_test"]["timestamp"].iloc[-1],
        "context": context,
        "no_lookahead": (
            "Scorer validation labels end before the test year; the scorer and "
            "PPO only use data available before the test window."
        ),
    }
    (fold_root / "fold_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return FoldPaths(
        year=test_year,
        root=fold_root,
        source_dir=source_dir,
        ppo_train_path=ppo_train_path,
        test_context_path=Path(str(context["context_path"])),
        scorer_scores_path=fold_root / "scorer" / "ppo_selection_scores.npz",
    )


def train_fold_scorer(
    paths: FoldPaths,
    *,
    scorer_seed: int,
    project_root: Path,
    skip_existing: bool,
) -> None:
    """Train a scorer only on pre-test files and export frozen score outputs."""
    scorer_root = paths.root / "scorer"
    checkpoint = scorer_root / "advanced" / "portfolio_tcn_f2.pt"
    if skip_existing and paths.scorer_scores_path.exists() and checkpoint.exists():
        print(f"[skip] scorer fold={paths.year}: existing artifacts", flush=True)
        return

    f2_dir = scorer_root / "f2_selected"
    _run_module(
        "fppo.prepare_scorer_data",
        ["--source-dir", paths.source_dir, "--out-dir", f2_dir, "--stage", "f2_selected"],
        project_root=project_root,
    )
    _run_module(
        "fppo.advanced_scorer_ablation",
        [
            "--source-dir", paths.source_dir,
            "--f2-data-dir", f2_dir,
            "--out-dir", scorer_root / "advanced",
            "--seed", scorer_seed,
            "--models", "portfolio_tcn_f2",
            "--device", "cpu",
        ],
        project_root=project_root,
    )
    _run_module(
        "fppo.build_ppo_scorer_scores",
        [
            "--source-dir", paths.source_dir,
            "--ridge-path", scorer_root / "advanced" / "ridge_f2.joblib",
            "--tcn-paths", checkpoint,
            "--out-path", paths.scorer_scores_path,
        ],
        project_root=project_root,
    )


def run_ppo_seed(
    paths: FoldPaths,
    seed: int,
    *,
    max_iters: int,
    device: str,
    project_root: Path,
    skip_existing: bool,
) -> Path:
    """Train/evaluate one independent PPO seed against the fold's frozen scorer."""
    run_dir = paths.root / "ppo" / f"seed_{seed}"
    if skip_existing and (run_dir / "eval.csv").exists() and (run_dir / "logs.csv").exists():
        print(f"[skip] PPO fold={paths.year} seed={seed}: existing artifacts", flush=True)
        return run_dir
    _run_script(
        "run_fppo.py",
        [
            "--run-dir", run_dir,
            "--data-path", paths.ppo_train_path,
            "--test-data-path", paths.test_context_path,
            "--selection-score-mode", "hybrid",
            "--selection-score-path", paths.scorer_scores_path,
            "--selection-score-key", "ridge75_tcn25",
            "--selection-score-lag", 1,
            "--selection-bias-scale", 0.5,
            "--seed", seed,
            "--max-iters", max_iters,
            "--device", device,
        ],
        project_root=project_root,
    )
    return run_dir


def _read_metrics(path: Path) -> dict[str, float]:
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_seed(paths: FoldPaths, seed: int, run_dir: Path, bootstrap_samples: int) -> dict[str, object]:
    """Collect metrics and uncertainty estimates for one completed seed run."""
    agent_metrics = _read_metrics(run_dir / "eval_plots" / "eval_metrics.json")
    equal_dir = run_dir / "equal_weight"
    equal_metrics = _read_metrics(equal_dir / "eval_metrics.json")
    agent_eval = pd.read_csv(run_dir / "eval.csv")
    equal_eval = pd.read_csv(equal_dir / "eval.csv")
    bootstrap = circular_block_bootstrap(
        wealth_to_returns(agent_eval),
        wealth_to_returns(equal_eval),
        block_length=10,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    bootstrap_path = paths.root / "bootstrap" / f"seed_{seed}_hybrid_vs_equal_weight.json"
    bootstrap_path.parent.mkdir(parents=True, exist_ok=True)
    bootstrap_path.write_text(json.dumps(bootstrap, indent=2), encoding="utf-8")
    return {
        "fold": paths.year,
        "seed": seed,
        "agent_total_return": float(agent_metrics["total_return"]),
        "agent_sharpe": float(agent_metrics["sharpe"]),
        "agent_max_drawdown": float(agent_metrics["max_drawdown"]),
        "agent_mean_turnover": float(agent_eval["turnover"].mean()),
        "equal_weight_total_return": float(equal_metrics["total_return"]),
        "equal_weight_sharpe": float(equal_metrics["sharpe"]),
        "equal_weight_max_drawdown": float(equal_metrics["max_drawdown"]),
        "return_advantage": float(agent_metrics["total_return"] - equal_metrics["total_return"]),
        "sharpe_advantage": float(agent_metrics["sharpe"] - equal_metrics["sharpe"]),
        "observed_terminal_wealth_advantage": float(bootstrap["observed_terminal_wealth_difference"]),
        "terminal_wealth_advantage_ci_low": float(bootstrap["terminal_wealth_difference_quantiles"][0]),
        "terminal_wealth_advantage_ci_high": float(bootstrap["terminal_wealth_difference_quantiles"][2]),
        "bootstrap_probability_nonpositive": float(bootstrap["probability_terminal_wealth_difference_nonpositive"]),
        "run_dir": str(run_dir),
    }


def _write_plots(summary: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grouped = summary.groupby("fold", as_index=False).agg(
        return_advantage_mean=("return_advantage", "mean"),
        return_advantage_std=("return_advantage", "std"),
        sharpe_advantage_mean=("sharpe_advantage", "mean"),
        sharpe_advantage_std=("sharpe_advantage", "std"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    axes[0].errorbar(
        grouped["fold"], grouped["return_advantage_mean"],
        yerr=grouped["return_advantage_std"].fillna(0.0), marker="o", capsize=4,
    )
    axes[0].axhline(0.0, color="black", linewidth=1)
    axes[0].set_title("Hybrid - Equal Weight Return")
    axes[0].set_ylabel("total return difference")
    axes[1].errorbar(
        grouped["fold"], grouped["sharpe_advantage_mean"],
        yerr=grouped["sharpe_advantage_std"].fillna(0.0), marker="o", capsize=4,
    )
    axes[1].axhline(0.0, color="black", linewidth=1)
    axes[1].set_title("Hybrid - Equal Weight Sharpe")
    axes[1].set_ylabel("Sharpe difference")
    for axis in axes:
        axis.set_xlabel("test year")
        axis.grid(alpha=0.25)
    figure.savefig(out_dir / "walk_forward_advantage.png", dpi=180)
    plt.close(figure)


def _write_seed_forest_plot(summary: pd.DataFrame, out_dir: Path, *, fold: int = 2025) -> None:
    """Plot paired-bootstrap uncertainty for one walk-forward evaluation year."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    subset = summary.loc[summary["fold"] == fold].sort_values("seed").copy()
    if subset.empty:
        return

    estimate = subset["return_advantage"].to_numpy() * 100.0
    ci_low = subset["terminal_wealth_advantage_ci_low"].to_numpy() * 100.0
    ci_high = subset["terminal_wealth_advantage_ci_high"].to_numpy() * 100.0
    errors = np.vstack((estimate - ci_low, ci_high - estimate))
    y = np.arange(len(subset))

    figure, axis = plt.subplots(figsize=(8.2, 3.7), constrained_layout=True)
    axis.errorbar(
        estimate,
        y,
        xerr=errors,
        fmt="o",
        color="#1f77b4",
        ecolor="#1f77b4",
        capsize=4,
        markersize=6,
        linewidth=1.6,
    )
    axis.axvline(0.0, color="black", linewidth=1)
    axis.set_yticks(y, [f"seed {seed}" for seed in subset["seed"]])
    axis.invert_yaxis()
    axis.set_xlabel("Hybrid − Equal Weight after-cost return advantage (percentage points)")
    axis.set_title(f"{fold} seed-wise advantage with paired 95% circular-block bootstrap CI")
    axis.grid(axis="x", alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(out_dir / f"hybrid_vs_equal_weight_{fold}_seed_forest.png", dpi=220)
    plt.close(figure)


def write_summary(rows: list[dict[str, object]], out_dir: Path) -> None:
    """Write fold/seed tables and comparison plots for walk-forward reporting."""
    summary = pd.DataFrame(rows).sort_values(["fold", "seed"])
    summary.to_csv(out_dir / "walk_forward_seed_summary.csv", index=False)
    grouped = summary.groupby("fold", as_index=False).agg(
        ppo_seeds=("seed", "count"),
        agent_return_mean=("agent_total_return", "mean"),
        agent_return_std=("agent_total_return", "std"),
        agent_sharpe_mean=("agent_sharpe", "mean"),
        agent_sharpe_std=("agent_sharpe", "std"),
        equal_weight_return=("equal_weight_total_return", "mean"),
        equal_weight_sharpe=("equal_weight_sharpe", "mean"),
        return_advantage_mean=("return_advantage", "mean"),
        return_advantage_std=("return_advantage", "std"),
        sharpe_advantage_mean=("sharpe_advantage", "mean"),
        terminal_advantage_ci_low_min=("terminal_wealth_advantage_ci_low", "min"),
        terminal_advantage_ci_high_max=("terminal_wealth_advantage_ci_high", "max"),
        bootstrap_nonpositive_probability_mean=("bootstrap_probability_nonpositive", "mean"),
    )
    grouped.to_csv(out_dir / "walk_forward_fold_summary.csv", index=False)
    _write_plots(summary, out_dir)
    _write_seed_forest_plot(summary, out_dir)
    positive_return_share = float((summary["return_advantage"] > 0.0).mean())
    positive_sharpe_share = float((summary["sharpe_advantage"] > 0.0).mean())
    report = {
        "seed_fold_runs": int(len(summary)),
        "folds": sorted(summary["fold"].unique().tolist()),
        "ppo_seeds": sorted(summary["seed"].unique().tolist()),
        "positive_return_advantage_share": positive_return_share,
        "positive_sharpe_advantage_share": positive_sharpe_share,
        "mean_return_advantage": float(summary["return_advantage"].mean()),
        "mean_sharpe_advantage": float(summary["sharpe_advantage"].mean()),
        "note": (
            "Bootstrap intervals are paired circular-block intervals within each "
            "year and seed. The scorer seed is fixed, so seed variation measures "
            "PPO training randomness conditional on that scorer."
        ),
    }
    (out_dir / "walk_forward_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("data/market_2015_2025"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/walk_forward_hybrid_p1"))
    parser.add_argument("--folds", type=int, nargs="+", default=DEFAULT_FOLDS)
    parser.add_argument("--ppo-seeds", type=int, nargs="+", default=DEFAULT_PPO_SEEDS)
    parser.add_argument("--scorer-seed", type=int, default=DEFAULT_SCORER_SEED)
    parser.add_argument("--max-iters", type=int, default=Config.max_iters)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bootstrap-samples", type=int, default=5_000)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.max_iters < 1 or args.bootstrap_samples < 1:
        raise ValueError("max_iters and bootstrap_samples must be positive.")
    folds = tuple(sorted(set(args.folds)))
    if not folds:
        raise ValueError("At least one fold is required.")
    source_dir = args.source_dir.resolve()
    master_path = source_dir / "all_data.csv"
    ticker_mapping_path = source_dir / "ticker_mapping.json"
    if not master_path.exists() or not ticker_mapping_path.exists():
        raise FileNotFoundError("source-dir must contain all_data.csv and ticker_mapping.json")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    project_root = _project_root()
    manifest = {
        "protocol": "expanding-window walk-forward with PPO multi-seed evaluation",
        "folds": list(folds),
        "ppo_seeds": list(args.ppo_seeds),
        "fixed_scorer_seed": args.scorer_seed,
        "max_iters": args.max_iters,
        "configuration": "P1 trainable hybrid PPO; no test-period hyperparameter tuning",
        "caveat": "The 2025 period remains an exposed corrected holdout re-evaluation.",
    }
    (out_dir / "walk_forward_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    rows: list[dict[str, object]] = []
    for fold in folds:
        paths = prepare_fold(master_path, ticker_mapping_path, out_dir, fold)
        if args.prepare_only:
            continue
        train_fold_scorer(
            paths,
            scorer_seed=args.scorer_seed,
            project_root=project_root,
            skip_existing=args.skip_existing,
        )
        for seed in args.ppo_seeds:
            run_dir = run_ppo_seed(
                paths,
                seed,
                max_iters=args.max_iters,
                device=args.device,
                project_root=project_root,
                skip_existing=args.skip_existing,
            )
            rows.append(summarize_seed(paths, seed, run_dir, args.bootstrap_samples))
    if not args.prepare_only:
        write_summary(rows, out_dir)
        print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
