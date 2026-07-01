from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRanker, LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor

from .prepare_scorer_data import cross_sectional_rank
from .supervised_scorer import (
    _monthly_rank_ic,
    evaluate_scores,
    load_scorer_split,
    set_seed,
    train_ridge,
)


@dataclass(frozen=True)
class TreeScorerConfig:
    seed: int = 42
    ridge_alpha: float = 10.0
    topk: int = 5
    one_way_cost_bps: float = 10.0
    lgbm_estimators: int = 400
    lgbm_learning_rate: float = 0.03
    lgbm_num_leaves: int = 15
    lgbm_max_depth: int = 5
    lgbm_min_child_samples: int = 100
    extra_trees_estimators: int = 500
    extra_trees_min_samples_leaf: int = 50
    ensemble_ridge_weight: float = 0.5
    n_jobs: int = -1


def _flatten_features(split: dict[str, np.ndarray]) -> np.ndarray:
    return split["X"].reshape(-1, split["X"].shape[-1]).astype(np.float32)


def _predict_matrix(model: Any, split: dict[str, np.ndarray]) -> np.ndarray:
    flat_scores = model.predict(_flatten_features(split))
    return np.asarray(flat_scores, dtype=np.float32).reshape(split["y_rank"].shape)


def ranker_labels(y_rank: np.ndarray) -> np.ndarray:
    """Convert per-date normalized ranks into integer relevance labels."""
    if y_rank.ndim != 2:
        raise ValueError("Expected rank targets with shape [date, asset].")
    asset_count = y_rank.shape[1]
    scaled = (np.asarray(y_rank, dtype=np.float64) + 1.0) * 0.5 * (asset_count - 1)
    return np.rint(scaled).clip(0, asset_count - 1).astype(np.int32)


def rank_blend(
    ridge_scores: np.ndarray,
    tree_scores: np.ndarray,
    ridge_weight: float,
) -> np.ndarray:
    """Blend model outputs after converting each date to comparable ranks."""
    if ridge_scores.shape != tree_scores.shape:
        raise ValueError("Scores must have the same [date, asset] shape.")
    weight = float(ridge_weight)
    if not 0.0 <= weight <= 1.0:
        raise ValueError("ridge_weight must be in [0, 1].")
    ridge_rank = cross_sectional_rank(ridge_scores)
    tree_rank = cross_sectional_rank(tree_scores)
    return (weight * ridge_rank + (1.0 - weight) * tree_rank).astype(np.float32)


def _common_lgbm_params(cfg: TreeScorerConfig) -> dict[str, Any]:
    return {
        "n_estimators": cfg.lgbm_estimators,
        "learning_rate": cfg.lgbm_learning_rate,
        "num_leaves": cfg.lgbm_num_leaves,
        "max_depth": cfg.lgbm_max_depth,
        "min_child_samples": cfg.lgbm_min_child_samples,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": cfg.seed,
        "n_jobs": cfg.n_jobs,
        "verbosity": -1,
    }


def train_tree_models(
    train: dict[str, np.ndarray],
    validation: dict[str, np.ndarray],
    cfg: TreeScorerConfig,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    set_seed(cfg.seed)
    train_x = _flatten_features(train)
    train_rank = train["y_rank"].reshape(-1).astype(np.float32)

    lgbm_regression = LGBMRegressor(
        objective="huber",
        **_common_lgbm_params(cfg),
    )
    lgbm_regression.fit(train_x, train_rank)

    asset_count = int(train["y_rank"].shape[1])
    train_groups = np.full(train["y_rank"].shape[0], asset_count, dtype=np.int32)
    lgbm_ranker = LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        label_gain=list(range(asset_count)),
        **_common_lgbm_params(cfg),
    )
    lgbm_ranker.fit(
        train_x,
        ranker_labels(train["y_rank"]).reshape(-1),
        group=train_groups,
    )

    extra_trees = ExtraTreesRegressor(
        n_estimators=cfg.extra_trees_estimators,
        max_features=0.8,
        min_samples_leaf=cfg.extra_trees_min_samples_leaf,
        bootstrap=False,
        random_state=cfg.seed,
        n_jobs=cfg.n_jobs,
    )
    extra_trees.fit(train_x, train_rank)

    models = {
        "lightgbm_regression": lgbm_regression,
        "lightgbm_lambdarank": lgbm_ranker,
        "extra_trees": extra_trees,
    }
    scores = {name: _predict_matrix(model, validation) for name, model in models.items()}
    return models, scores


def _feature_importance_frame(
    models: dict[str, Any],
    feature_names: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model_name, model in models.items():
        importance = np.asarray(model.feature_importances_, dtype=np.float64)
        normalized = importance / importance.sum() if importance.sum() > 0 else importance
        for feature_name, raw, share in zip(feature_names, importance, normalized):
            rows.append(
                {
                    "model": model_name,
                    "feature": str(feature_name),
                    "importance": float(raw),
                    "importance_share": float(share),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["model", "importance_share"],
        ascending=[True, False],
    )


def _plot_comparison(
    metrics: pd.DataFrame,
    daily_by_model: dict[str, pd.DataFrame],
    out_dir: Path,
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(out_dir / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
    for name, daily in daily_by_model.items():
        rolling = daily["rank_ic"].rolling(20, min_periods=5).mean()
        axes[0].plot(pd.to_datetime(daily["timestamp"]), rolling, label=name)
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_title("2024 Validation: 20-Day Rolling RankIC")
    axes[0].grid(alpha=0.25)
    axes[0].legend(ncol=2, fontsize=8)

    x = np.arange(len(metrics))
    width = 0.38
    axes[1].bar(
        x - width / 2,
        metrics["rank_ic_mean"],
        width,
        label="Mean RankIC",
    )
    axes[1].bar(
        x + width / 2,
        metrics["after_cost_top_bottom_spread_mean"],
        width,
        label="After-cost spread",
    )
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xticks(x, metrics["model"], rotation=20, ha="right")
    axes[1].set_title("Ranking Quality and Economic Spread")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()
    figure.savefig(out_dir / "tree_scorer_comparison.png", dpi=170)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    axis.bar(metrics["model"], metrics["mean_one_way_turnover"])
    axis.set_title("Top/Bottom Portfolio One-Way Turnover")
    axis.set_ylabel("Mean turnover")
    axis.tick_params(axis="x", rotation=20)
    axis.grid(axis="y", alpha=0.25)
    figure.savefig(out_dir / "tree_scorer_turnover.png", dpi=170)
    plt.close(figure)


def run_tree_scorer_ablation(
    data_dir: Path,
    out_dir: Path,
    cfg: TreeScorerConfig,
) -> dict[str, Any]:
    train = load_scorer_split(data_dir / "train.npz")
    validation = load_scorer_split(data_dir / "valid.npz")
    horizon = int(np.asarray(train["horizon"]).item())
    out_dir.mkdir(parents=True, exist_ok=True)

    ridge, ridge_scores = train_ridge(
        train,
        validation,
        alpha=cfg.ridge_alpha,
        target_key="y_rank",
    )
    tree_models, tree_scores = train_tree_models(train, validation, cfg)
    all_scores = {"ridge": ridge_scores, **tree_scores}

    metrics_by_model: dict[str, dict[str, float]] = {}
    daily_by_model: dict[str, pd.DataFrame] = {}
    for name, scores in all_scores.items():
        metrics, daily = evaluate_scores(
            scores,
            validation["y_return"],
            validation["timestamps"],
            horizon=horizon,
            topk=cfg.topk,
            one_way_cost_bps=cfg.one_way_cost_bps,
        )
        metrics_by_model[name] = metrics
        daily_by_model[name] = daily

    best_tree = max(
        tree_scores,
        key=lambda name: metrics_by_model[name]["rank_ic_mean"],
    )
    ensemble_name = f"ridge_{best_tree}_ensemble"
    ensemble_scores = rank_blend(
        ridge_scores,
        tree_scores[best_tree],
        ridge_weight=cfg.ensemble_ridge_weight,
    )
    ensemble_metrics, ensemble_daily = evaluate_scores(
        ensemble_scores,
        validation["y_return"],
        validation["timestamps"],
        horizon=horizon,
        topk=cfg.topk,
        one_way_cost_bps=cfg.one_way_cost_bps,
    )
    metrics_by_model[ensemble_name] = ensemble_metrics
    daily_by_model[ensemble_name] = ensemble_daily

    joblib.dump(ridge, out_dir / "ridge.joblib")
    for name, model in tree_models.items():
        joblib.dump(model, out_dir / f"{name}.joblib")
    for name, daily in daily_by_model.items():
        daily.to_csv(out_dir / f"{name}_validation_daily.csv", index=False)
        _monthly_rank_ic(daily).to_csv(
            out_dir / f"{name}_validation_monthly.csv",
            index=False,
        )

    metrics_frame = pd.DataFrame(
        [{"model": name, **metrics} for name, metrics in metrics_by_model.items()]
    ).sort_values("rank_ic_mean", ascending=False)
    metrics_frame.to_csv(out_dir / "tree_scorer_summary.csv", index=False)
    _feature_importance_frame(
        tree_models,
        train["feature_names"],
    ).to_csv(out_dir / "tree_feature_importance.csv", index=False)
    _plot_comparison(metrics_frame, daily_by_model, out_dir)

    summary = {
        "data_dir": str(data_dir),
        "validation_period": "2024",
        "test_evaluated": False,
        "target": "rank",
        "selection_rule": (
            "Compare models on 2024 validation RankIC, ICIR, after-cost spread, "
            "monthly stability, and turnover; keep the 2025 test set sealed."
        ),
        "config": asdict(cfg),
        "best_tree_by_rank_ic": best_tree,
        "ensemble_model": ensemble_name,
        "models": metrics_by_model,
    }
    (out_dir / "tree_scorer_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare tree-based stock scorers.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/scorer_f2_selected"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/scorer_tree_ablation"),
    )
    parser.add_argument("--seed", type=int, default=TreeScorerConfig.seed)
    parser.add_argument("--topk", type=int, default=TreeScorerConfig.topk)
    parser.add_argument(
        "--one-way-cost-bps",
        type=float,
        default=TreeScorerConfig.one_way_cost_bps,
    )
    parser.add_argument(
        "--ensemble-ridge-weight",
        type=float,
        default=TreeScorerConfig.ensemble_ridge_weight,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TreeScorerConfig(
        seed=args.seed,
        topk=args.topk,
        one_way_cost_bps=args.one_way_cost_bps,
        ensemble_ridge_weight=args.ensemble_ridge_weight,
    )
    summary = run_tree_scorer_ablation(args.data_dir, args.out_dir, cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
