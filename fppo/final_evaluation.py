from __future__ import annotations

"""Freeze selected artifacts and run the final holdout evidence pipeline.

The workflow copies chosen checkpoints/scores, verifies their hashes, prepares
an evaluation file with history-only context, then runs models and baselines
under one documented protocol.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .evaluation_protocol import write_split_with_history_context
except ImportError:
    from evaluation_protocol import write_split_with_history_context


FINAL_MODEL_NAMES = (
    "no_scorer",
    "ridge_only",
    "frozen_blend",
    "trainable_hybrid",
)
BASELINES = ("buy_and_hold", "equal_weight", "risk_parity", "min_vol")


def _configure_plot_cache() -> None:
    cache_root = Path(tempfile.gettempdir()) / "fppo-final-evaluation"
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_root / "xdg"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_source_splits(source_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assert the final holdout is a sorted, unique, in-master 2025 split."""
    master = pd.read_csv(source_dir / "all_data.csv")
    test = pd.read_csv(source_dir / "test.csv")
    master_dates = pd.to_datetime(master["timestamp"], errors="raise")
    test_dates = pd.to_datetime(test["timestamp"], errors="raise")
    if test_dates.min() < pd.Timestamp("2025-01-01"):
        raise ValueError("Final test split contains dates before 2025.")
    if test_dates.max() >= pd.Timestamp("2026-01-01"):
        raise ValueError("Final test split contains dates after 2025.")
    if not test_dates.is_monotonic_increasing or test_dates.duplicated().any():
        raise ValueError("Final test timestamps must be sorted and unique.")
    if not set(test["timestamp"]).issubset(set(master["timestamp"])):
        raise ValueError("Final test timestamps are not contained in all_data.csv.")
    if not master_dates.is_monotonic_increasing or master_dates.duplicated().any():
        raise ValueError("Master timestamps must be sorted and unique.")
    return master, test


def _write_context_test(
    source_dir: Path,
    out_path: Path,
    history_rows: int,
) -> dict[str, object]:
    """Add only pre-test history needed to construct the first evaluation state."""
    _validate_source_splits(source_dir)
    metadata = write_split_with_history_context(
        source_dir / "all_data.csv",
        source_dir / "test.csv",
        out_path,
        history_rows,
    )
    return {
        **metadata,
        "test_start": metadata["evaluation_start"],
        "test_end": metadata["evaluation_end"],
        "test_rows": metadata["evaluation_rows"],
    }


def freeze_models(
    project_root: Path,
    out_dir: Path,
    scorer_bundle: Path,
    model_root: Path,
    chosen_default: str,
) -> dict[str, object]:
    """Copy selected checkpoints and scorer bundle into a hash-locked manifest."""
    if chosen_default not in FINAL_MODEL_NAMES:
        raise ValueError(
            f"Chosen default must be one of {FINAL_MODEL_NAMES}, got {chosen_default!r}."
        )
    frozen_dir = out_dir / "frozen"
    frozen_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {"models": {}}
    # Freeze exact bytes before holdout replay, preventing later training edits
    # from silently changing the model evaluated in the final report.
    for model_name in FINAL_MODEL_NAMES:
        relative_path = model_root / model_name / "checkpoint.pt"
        source = project_root / relative_path
        if not source.exists():
            raise FileNotFoundError(f"Missing final checkpoint: {source}")
        destination = frozen_dir / f"{model_name}.pt"
        shutil.copy2(source, destination)
        manifest["models"][model_name] = {
            "source": str(relative_path),
            "frozen_path": str(destination.relative_to(project_root)),
            "sha256": _sha256(destination),
        }

    source_bundle = project_root / scorer_bundle
    if not source_bundle.exists():
        raise FileNotFoundError(f"Missing scorer bundle: {source_bundle}")
    frozen_bundle = frozen_dir / "ppo_selection_scores.npz"
    shutil.copy2(source_bundle, frozen_bundle)
    manifest["scorer_bundle"] = {
        "source": str(scorer_bundle),
        "frozen_path": str(frozen_bundle.relative_to(project_root)),
        "sha256": _sha256(frozen_bundle),
    }
    manifest["selection"] = {
        "chosen_default": chosen_default,
        "selection_basis": "corrected 2024 development results only",
        "test_used_for_selection": False,
        "prior_invalid_2025_artifacts_existed": True,
        "evaluation_status": "corrected holdout re-evaluation; not a pristine sealed test",
    }
    manifest_path = out_dir / "frozen_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _verify_manifest(project_root: Path, manifest: dict[str, object]) -> None:
    """Fail closed if any frozen model or scorer byte sequence has changed."""
    models = manifest["models"]
    for model_name, metadata in models.items():
        path = project_root / metadata["frozen_path"]
        if _sha256(path) != metadata["sha256"]:
            raise ValueError(f"Frozen checkpoint hash mismatch: {model_name}")
    bundle = manifest["scorer_bundle"]
    bundle_path = project_root / bundle["frozen_path"]
    if _sha256(bundle_path) != bundle["sha256"]:
        raise ValueError("Frozen scorer bundle hash mismatch.")


def _run_backtests(
    project_root: Path,
    out_dir: Path,
    context_path: Path,
    manifest: dict[str, object],
    device: str,
) -> None:
    """Launch frozen-model sequential backtests using the shared test context."""
    scorer_path = project_root / manifest["scorer_bundle"]["frozen_path"]
    for model_name, metadata in manifest["models"].items():
        run_dir = out_dir / "runs" / model_name
        cmd = [
            sys.executable,
            str(project_root / "run_fppo.py"),
            "--run-dir",
            str(run_dir),
            "--backtest",
            "--checkpoint",
            str(project_root / metadata["frozen_path"]),
            "--data-path",
            str(project_root / "data/market_2015_2025/train.csv"),
            "--test-data-path",
            str(context_path),
            "--selection-score-path",
            str(scorer_path),
            "--device",
            device,
        ]
        subprocess.run(cmd, cwd=project_root, check=True)


def _load_metrics(path: Path) -> dict[str, float]:
    return json.loads(path.read_text(encoding="utf-8"))


def _build_summary(out_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    run_root = out_dir / "runs"
    for model_name in FINAL_MODEL_NAMES:
        run_dir = run_root / model_name
        metrics = _load_metrics(run_dir / "eval_plots/eval_metrics.json")
        evaluation = pd.read_csv(run_dir / "eval.csv")
        rows.append(
            {
                "model": model_name,
                "category": "PPO",
                **metrics,
                "mean_turnover_l1": float(evaluation["turnover"].mean()),
                "mean_turnover_one_way": float(
                    evaluation["turnover_one_way"].mean()
                    if "turnover_one_way" in evaluation.columns
                    else 0.5 * evaluation["turnover"].mean()
                ),
                "mean_selection_ic": float(evaluation["selection_ic"].mean()),
                "mean_selection_rank_ic": float(
                    evaluation["selection_rank_ic"].mean()
                ),
                "mean_top_bottom_spread": float(
                    evaluation["top_bottom_spread"].mean()
                ),
            }
        )

    baseline_source = run_root / "frozen_blend"
    for baseline in BASELINES:
        metrics = _load_metrics(baseline_source / baseline / "eval_metrics.json")
        rows.append(
            {
                "model": baseline,
                "category": "Baseline",
                **metrics,
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "final_2025_summary.csv", index=False)
    return frame


def _plot_results(
    out_dir: Path,
    summary: pd.DataFrame,
    chosen_default: str,
) -> None:
    _configure_plot_cache()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_root = out_dir / "runs"
    labels = {
        "no_scorer": "PPO: No Scorer",
        "ridge_only": "PPO: Ridge",
        "frozen_blend": "PPO: Frozen Blend",
        "trainable_hybrid": "PPO: Hybrid",
        "buy_and_hold": "Buy-and-Hold",
        "equal_weight": "Equal Weight",
        "risk_parity": "Risk Parity",
        "min_vol": "Min-Vol",
    }
    figure, ax = plt.subplots(figsize=(11, 6))
    for model_name in FINAL_MODEL_NAMES:
        frame = pd.read_csv(run_root / model_name / "eval.csv")
        ax.plot(
            pd.to_datetime(frame["timestamp"]),
            frame["wealth"],
            label=labels[model_name],
            linewidth=2.0 if model_name == chosen_default else 1.3,
        )
    baseline_source = run_root / "frozen_blend"
    for baseline in BASELINES:
        frame = pd.read_csv(baseline_source / baseline / "eval.csv")
        ax.plot(
            pd.to_datetime(frame["timestamp"]),
            frame["wealth"],
            label=labels[baseline],
            linestyle="--",
            alpha=0.8,
        )
    ax.set_title("Corrected 2025 Holdout Re-evaluation")
    ax.set_xlabel("Date")
    ax.set_ylabel("Wealth")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=9)
    figure.tight_layout()
    figure.savefig(out_dir / "final_2025_wealth.png", dpi=180)
    plt.close(figure)

    ordered = summary.sort_values("sharpe", ascending=False)
    figure, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    axes[0].bar(ordered["model"], ordered["total_return"])
    axes[0].set_title("Total Return")
    axes[1].bar(ordered["model"], ordered["sharpe"])
    axes[1].set_title("Sharpe")
    axes[2].bar(ordered["model"], ordered["max_drawdown"])
    axes[2].set_title("Max Drawdown")
    for ax in axes:
        ax.tick_params(axis="x", rotation=55)
        ax.grid(axis="y", alpha=0.25)
    figure.savefig(out_dir / "final_2025_metrics.png", dpi=180)
    plt.close(figure)


def _write_decision(
    out_dir: Path,
    summary: pd.DataFrame,
    context: dict[str, object],
    chosen_default: str,
) -> None:
    ranked = summary.sort_values("sharpe", ascending=False)
    best_return = summary.loc[summary["total_return"].idxmax()]
    best_sharpe = ranked.iloc[0]
    lines = [
        "# Corrected 2025 Holdout Re-evaluation",
        "",
        "This evaluation corrects the scorer timing and metric bugs found after an",
        "earlier 2025 artifact had already been generated. It is therefore a",
        "holdout re-evaluation, not a pristine sealed test.",
        "",
        f"- Test period: {context['test_start']} to {context['test_end']}",
        f"- Development-selected candidate: {chosen_default}",
        f"- Best total return: {best_return['model']} ({best_return['total_return']:.4f})",
        f"- Best Sharpe: {best_sharpe['model']} ({best_sharpe['sharpe']:.4f})",
        "",
        f"The {chosen_default} model remains the candidate chosen from the corrected",
        "2024 development results regardless of the 2025 ranking. No model or",
        "hyperparameter changes should be made from these 2025 results.",
        "",
        "See `final_2025_summary.csv`, `final_2025_wealth.png`, and",
        "`final_2025_metrics.png` for the report-ready artifacts.",
    ]
    (out_dir / "FINAL_2025_RESULTS.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze models and run a corrected 2025 holdout re-evaluation. "
            "This is not a pristine sealed test because earlier invalid "
            "artifacts exposed the period."
        )
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("data/market_2015_2025"),
    )
    parser.add_argument(
        "--scorer-bundle",
        type=Path,
        default=Path("data/ppo_selection_scores.npz"),
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path("runs/scorer_ordered_p1_fixed"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/final_2025_p1_repro"),
    )
    parser.add_argument(
        "--chosen-default",
        choices=FINAL_MODEL_NAMES,
        default="trainable_hybrid",
    )
    parser.add_argument("--history-rows", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--refresh-existing",
        action="store_true",
        help=(
            "Recompute backtests and summaries from the already frozen "
            "artifacts without changing model selection."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    out_dir = project_root / args.out_dir
    completion_marker = out_dir / "FINAL_TEST_COMPLETED.json"
    if completion_marker.exists() and not args.refresh_existing:
        raise RuntimeError(
            f"Holdout re-evaluation is already completed at {out_dir}; refusing to rerun."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    context_path = out_dir / "final_2025_with_context.csv"
    context = _write_context_test(
        project_root / args.source_dir,
        context_path,
        history_rows=args.history_rows,
    )
    manifest_path = out_dir / "frozen_manifest.json"
    if args.refresh_existing:
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Cannot refresh without an existing frozen manifest: {manifest_path}"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        frozen_choice = manifest["selection"]["chosen_default"]
        if frozen_choice != args.chosen_default:
            raise ValueError(
                "Refresh cannot change the development-selected candidate: "
                f"frozen={frozen_choice!r}, requested={args.chosen_default!r}."
            )
    else:
        manifest = freeze_models(
            project_root,
            out_dir,
            scorer_bundle=args.scorer_bundle,
            model_root=args.model_root,
            chosen_default=args.chosen_default,
        )
    _verify_manifest(project_root, manifest)
    _run_backtests(
        project_root,
        out_dir,
        context_path,
        manifest,
        device=args.device,
    )
    summary = _build_summary(out_dir)
    _plot_results(out_dir, summary, args.chosen_default)
    _write_decision(out_dir, summary, context, args.chosen_default)
    completion_marker.write_text(
        json.dumps(
            {
                "completed": True,
                "test_period": [context["test_start"], context["test_end"]],
                "evaluation_status": "corrected holdout re-evaluation; not pristine sealed",
                "chosen_default": args.chosen_default,
                "manifest_sha256": _sha256(out_dir / "frozen_manifest.json"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
