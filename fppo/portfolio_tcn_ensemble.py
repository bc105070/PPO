from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .advanced_scorer_ablation import (
    AdvancedScorerConfig,
    AdvancedStockScorer,
    AnchoredDateDataset,
    _aligned_temporal_dataset,
    _predict,
)
from .prepare_scorer_data import cross_sectional_rank
from .supervised_scorer import evaluate_scores, load_scorer_split, train_ridge
from .temporal_scorer import build_temporal_sequence_features


def _config_from_checkpoint(payload: dict[str, object]) -> AdvancedScorerConfig:
    raw = payload["config"]
    if not isinstance(raw, dict):
        raise ValueError("Checkpoint config must be a dictionary.")
    allowed = {field.name for field in fields(AdvancedScorerConfig)}
    return AdvancedScorerConfig(**{key: value for key, value in raw.items() if key in allowed})


def _rank_normalize(scores: np.ndarray) -> np.ndarray:
    return cross_sectional_rank(scores).astype(np.float32)


def _load_scores(
    checkpoint_path: Path,
    validation_dataset: AnchoredDateDataset,
) -> np.ndarray:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = _config_from_checkpoint(payload)
    temporal = validation_dataset.temporal_dataset
    model = AdvancedStockScorer(
        sequence_feature_dim=temporal.sequence_features.shape[-1],
        static_feature_dim=temporal.static_features.shape[-1],
        use_attention=False,
        anchored=False,
        cfg=cfg,
    )
    model.load_state_dict(payload["model_state"])
    loader = DataLoader(
        validation_dataset,
        batch_size=cfg.batch_dates,
        shuffle=False,
        num_workers=0,
    )
    return _predict(model, loader, torch.device("cpu"))


def run_ensemble(
    source_dir: Path,
    f2_data_dir: Path,
    run_dirs: tuple[Path, ...],
    out_dir: Path,
) -> pd.DataFrame:
    if len(run_dirs) < 2:
        raise ValueError("At least two seed run directories are required.")
    master = pd.read_csv(source_dir / "all_data.csv")
    sequence_features, master_timestamps = build_temporal_sequence_features(master)
    train_split = load_scorer_split(f2_data_dir / "train.npz")
    valid_split = load_scorer_split(f2_data_dir / "valid.npz")
    temporal_valid = _aligned_temporal_dataset(
        sequence_features,
        master_timestamps,
        valid_split,
        sequence_length=AdvancedScorerConfig.sequence_length,
    )
    validation_dataset = AnchoredDateDataset(
        temporal_valid,
        np.zeros_like(valid_split["y_rank"], dtype=np.float32),
        valid_split["y_return"],
    )
    ridge, ridge_scores = train_ridge(
        train_split,
        valid_split,
        alpha=AdvancedScorerConfig.ridge_alpha,
        target_key="y_rank",
    )
    del ridge

    seed_scores: list[np.ndarray] = []
    names: list[str] = []
    for run_dir in run_dirs:
        checkpoint = run_dir / "portfolio_tcn_f2.pt"
        scores = _load_scores(checkpoint, validation_dataset)
        seed_scores.append(_rank_normalize(scores))
        names.append(run_dir.name)

    ridge_rank = _rank_normalize(ridge_scores)
    ensemble_rank = np.mean(seed_scores, axis=0).astype(np.float32)
    scores_by_model = {
        "ridge_f2": ridge_rank,
        **{name: scores for name, scores in zip(names, seed_scores, strict=True)},
        "portfolio_tcn_ensemble": ensemble_rank,
        "ridge75_tcn25": 0.75 * ridge_rank + 0.25 * ensemble_rank,
        "ridge50_tcn50": 0.50 * ridge_rank + 0.50 * ensemble_rank,
        "ridge25_tcn75": 0.25 * ridge_rank + 0.75 * ensemble_rank,
    }

    horizon = int(np.asarray(valid_split["horizon"]).item())
    rows: list[dict[str, float | str]] = []
    for model_name, scores in scores_by_model.items():
        metrics, _ = evaluate_scores(
            scores,
            valid_split["y_return"],
            valid_split["timestamps"],
            horizon=horizon,
            topk=AdvancedScorerConfig.topk,
            one_way_cost_bps=AdvancedScorerConfig.one_way_cost_bps,
        )
        rows.append({"model": model_name, **metrics})

    out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows).sort_values(
        ["after_cost_top_bottom_spread_mean", "rank_ic_mean"],
        ascending=False,
    )
    frame.to_csv(out_dir / "portfolio_tcn_ensemble_summary.csv", index=False)
    np.savez_compressed(
        out_dir / "portfolio_tcn_ensemble_scores.npz",
        timestamps=valid_split["timestamps"],
        **scores_by_model,
    )
    best = frame.iloc[0].to_dict()
    (out_dir / "portfolio_tcn_ensemble_decision.json").write_text(
        json.dumps(
            {
                "validation_period": "2024",
                "test_evaluated": False,
                "seed_runs": names,
                "best_by_after_cost_spread": best,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate multi-seed Portfolio-TCN and Ridge blends."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("data/market_2015_2025"),
    )
    parser.add_argument(
        "--f2-data-dir",
        type=Path,
        default=Path("data/scorer_f2_selected"),
    )
    parser.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/scorer_portfolio_tcn_ensemble"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = run_ensemble(
        args.source_dir,
        args.f2_data_dir,
        tuple(args.run_dirs),
        args.out_dir,
    )
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
