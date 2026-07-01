"""Compare PPO with no scorer, Ridge, and a Ridge/Portfolio-TCN blend."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .selection_ablation import (
    Variant,
    _load_json,
    _plot_selection_metrics,
    _plot_wealth,
    _run_variant,
    _safe_mean,
)

import pandas as pd

from .config import Config
from .evaluation_protocol import write_split_with_history_context


VARIANTS = [
    Variant(
        name="no_scorer",
        description="PPO without an asset-selection prior.",
        overrides={
            "selection_score_mode": "none",
            "selection_bias_scale": 0.0,
            "selection_topk": 0,
        },
    ),
    Variant(
        name="ridge_only",
        description="PPO with frozen F2 Ridge scores.",
        overrides={
            "selection_score_mode": "external",
            "selection_score_key": "ridge",
            "selection_bias_scale": 0.5,
            "selection_topk": 0,
        },
    ),
    Variant(
        name="frozen_blend",
        description="PPO with frozen 75% Ridge and 25% Portfolio-TCN scores.",
        overrides={
            "selection_score_mode": "external",
            "selection_score_key": "ridge75_tcn25",
            "selection_bias_scale": 0.5,
            "selection_topk": 0,
        },
    ),
    Variant(
        name="trainable_hybrid",
        description="PPO with the frozen blend plus a trainable residual scorer.",
        overrides={
            "selection_score_mode": "hybrid",
            "selection_score_key": "ridge75_tcn25",
            "selection_bias_scale": 0.5,
            "selection_topk": 0,
        },
    ),
]


def _summarize(variant: Variant, run_dir: Path) -> dict[str, object]:
    eval_df = pd.read_csv(run_dir / "eval.csv")
    logs_df = pd.read_csv(run_dir / "logs.csv")
    metrics = _load_json(run_dir / "eval_plots" / "eval_metrics.json")
    wealth = pd.to_numeric(eval_df["wealth"], errors="coerce").dropna()
    return {
        "variant": variant.name,
        "description": variant.description,
        "final_wealth": float(wealth.iloc[-1]),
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
        "mean_selection_ic_eval": _safe_mean(eval_df, "selection_ic"),
        "mean_topk_hit_rate_eval": _safe_mean(eval_df, "topk_hit_rate"),
        "last20_approx_kl": _safe_mean(logs_df.tail(20), "approx_kl"),
        "last20_clip_fraction": _safe_mean(logs_df.tail(20), "clip_fraction"),
        "run_dir": str(run_dir),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/scorer_ppo_ablation"),
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("data/market_2015_2025/train.csv"),
    )
    parser.add_argument(
        "--test-data-path",
        type=Path,
        default=Path("data/market_2015_2025/valid.csv"),
    )
    parser.add_argument("--master-data-path", type=Path, default=None)
    parser.add_argument(
        "--selection-score-path",
        type=Path,
        default=Path("data/ppo_selection_scores.npz"),
    )
    parser.add_argument("--max-iters", type=int, default=Config.max_iters)
    parser.add_argument("--rollout-len", type=int, default=Config.rollout_len)
    parser.add_argument("--batch-envs", type=int, default=Config.batch_envs)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args(argv)

    if not args.data_path.exists():
        raise FileNotFoundError(f"Training data file not found: {args.data_path}")
    if not args.test_data_path.exists():
        raise FileNotFoundError(
            f"Development data file not found: {args.test_data_path}"
        )
    if args.data_path.resolve() == args.test_data_path.resolve():
        raise ValueError("Training and development data paths must be different.")
    if not args.selection_score_path.exists():
        raise FileNotFoundError(
            f"Selection score bundle not found: {args.selection_score_path}"
        )
    master_data_path = args.master_data_path or args.data_path.parent / "all_data.csv"
    if not master_data_path.exists():
        raise FileNotFoundError(f"Master data file not found: {master_data_path}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    context = write_split_with_history_context(
        master_data_path,
        args.test_data_path,
        args.out_dir / "development_with_context.csv",
        history_rows=Config.win_len,
    )
    common = {
        "data_path": args.data_path,
        "test_data_path": Path(str(context["context_path"])),
        "selection_score_path": args.selection_score_path,
        "selection_score_lag": Config.selection_score_lag,
        "max_iters": args.max_iters,
        "rollout_len": args.rollout_len,
        "batch_envs": args.batch_envs,
        "seed": args.seed,
    }
    manifest = {
        "development_period": "2024",
        "test_2025_evaluated": False,
        "development_context": context,
        "variants": [
            {
                "name": variant.name,
                "description": variant.description,
                "overrides": variant.overrides,
            }
            for variant in VARIANTS
        ],
        "common_args": {key: str(value) for key, value in common.items()},
    }
    (args.out_dir / "scorer_ppo_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    for variant in VARIANTS:
        _run_variant(
            variant,
            args.out_dir / variant.name,
            common,
            args.dry_run,
            args.skip_existing,
        )
    if args.dry_run:
        return

    summary = pd.DataFrame(
        [_summarize(variant, args.out_dir / variant.name) for variant in VARIANTS]
    )
    summary.to_csv(args.out_dir / "scorer_ppo_summary.csv", index=False)
    runs = [
        (variant.name, pd.read_csv(args.out_dir / variant.name / "eval.csv"))
        for variant in VARIANTS
    ]
    _plot_wealth(runs, args.out_dir / "scorer_ppo_wealth.png")
    _plot_selection_metrics(
        runs,
        args.out_dir / "scorer_ppo_selection_metrics.png",
    )
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
