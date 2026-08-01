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
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .advanced_scorer_ablation import topk_pairwise_loss
from .prepare_scorer_data import (
    _asset_indices,
    _matrix,
    build_f3_features,
    cross_sectional_rank,
)
from .supervised_scorer import (
    _monthly_rank_ic,
    evaluate_scores,
    load_scorer_split,
    set_seed,
    train_ridge,
)
from .temporal_scorer import (
    SEQUENCE_FEATURE_NAMES,
    SmallTCNEncoder,
    TemporalDateDataset,
    build_temporal_sequence_features,
    cross_sectional_correlation,
)


@dataclass(frozen=True)
class RelationalScorerConfig:
    seed: int = 42
    sequence_length: int = 60
    relation_window: int = 60
    relation_topk: int = 5
    tcn_channels: int = 24
    model_dim: int = 32
    head_hidden: int = 32
    dropout: float = 0.15
    learning_rate: float = 2e-4
    weight_decay: float = 5e-4
    batch_dates: int = 16
    max_epochs: int = 30
    patience: int = 7
    regression_weight: float = 0.2
    topk_loss_weight: float = 0.5
    checkpoint_spread_weight: float = 4.0
    checkpoint_positive_weight: float = 0.02
    checkpoint_turnover_weight: float = 0.005
    topk: int = 5
    one_way_cost_bps: float = 10.0
    ridge_alpha: float = 10.0
    device: str = "cpu"


def build_rolling_correlation_relations(
    close: np.ndarray,
    relation_window: int = 60,
    relation_topk: int = 5,
) -> np.ndarray:
    """Build causal signed top-k correlation weights as [time, asset, asset]."""
    if close.ndim != 2:
        raise ValueError(f"Expected close [time, asset], got {close.shape}.")
    if relation_window <= 1:
        raise ValueError("relation_window must be greater than 1.")
    timeline, asset_count = close.shape
    k = max(1, min(int(relation_topk), max(asset_count - 1, 1)))
    returns = np.full_like(close, np.nan, dtype=np.float64)
    returns[1:] = close[1:] / np.maximum(close[:-1], 1e-12) - 1.0
    relations = np.zeros((timeline, asset_count, asset_count), dtype=np.float32)

    for end in range(relation_window, timeline):
        window = returns[end - relation_window + 1 : end + 1]
        if not np.isfinite(window).all():
            continue
        standardized = window - window.mean(axis=0, keepdims=True)
        scale = standardized.std(axis=0, ddof=0, keepdims=True)
        standardized = standardized / np.maximum(scale, 1e-12)
        corr = standardized.T @ standardized / float(relation_window)
        np.fill_diagonal(corr, 0.0)
        abs_corr = np.abs(corr)
        for asset in range(asset_count):
            neighbors = np.argpartition(abs_corr[asset], -k)[-k:]
            weights = corr[asset, neighbors]
            denominator = np.sum(np.abs(weights))
            if denominator > 1e-12:
                relations[end, asset, neighbors] = (weights / denominator).astype(
                    np.float32
                )
    return relations


class RelationalDateDataset(Dataset):
    def __init__(
        self,
        temporal_dataset: TemporalDateDataset,
        relation_weights: np.ndarray,
        forward_returns: np.ndarray,
    ):
        if relation_weights.ndim != 3:
            raise ValueError("relation_weights must be [time, asset, asset].")
        if forward_returns.shape != temporal_dataset.targets.shape:
            raise ValueError("forward_returns must align with temporal targets.")
        self.temporal_dataset = temporal_dataset
        self.relation_weights = relation_weights.astype(np.float32)
        self.forward_returns = forward_returns.astype(np.float32)
        asset_count = temporal_dataset.targets.shape[1]
        if relation_weights.shape[1:] != (asset_count, asset_count):
            raise ValueError("relation asset dimensions do not match targets.")
        for row_index in temporal_dataset.row_indices:
            if not np.isfinite(relation_weights[int(row_index)]).all():
                raise ValueError(f"Non-finite relation row at master index {row_index}.")

    def __len__(self) -> int:
        return len(self.temporal_dataset)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sequences, static_features, target_rank = self.temporal_dataset[index]
        row_index = int(self.temporal_dataset.row_indices[index])
        return (
            sequences,
            static_features,
            torch.from_numpy(self.relation_weights[row_index]),
            target_rank,
            torch.from_numpy(self.forward_returns[index]),
        )


class RelationalStockScorer(nn.Module):
    def __init__(
        self,
        sequence_feature_dim: int,
        static_feature_dim: int,
        cfg: RelationalScorerConfig,
    ):
        super().__init__()
        self.encoder = SmallTCNEncoder(
            input_dim=sequence_feature_dim,
            channels=cfg.tcn_channels,
            dropout=cfg.dropout,
        )
        self.asset_projection = nn.Sequential(
            nn.Linear(cfg.tcn_channels + static_feature_dim, cfg.model_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(cfg.model_dim * 2, cfg.head_hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.head_hidden, 1),
        )

    def forward(
        self,
        sequences: torch.Tensor,
        static_features: torch.Tensor,
        relation_weights: torch.Tensor,
    ) -> torch.Tensor:
        if sequences.ndim != 4:
            raise ValueError("Expected sequences [batch, asset, time, feature].")
        batch_size, asset_count, sequence_length, feature_dim = sequences.shape
        encoded = self.encoder(
            sequences.reshape(batch_size * asset_count, sequence_length, feature_dim)
        ).reshape(batch_size, asset_count, -1)
        own = self.asset_projection(torch.cat([encoded, static_features], dim=-1))
        neighbor = torch.bmm(relation_weights, own)
        return self.head(torch.cat([own, neighbor], dim=-1)).squeeze(-1)


def relational_ranking_loss(
    prediction: torch.Tensor,
    target_rank: torch.Tensor,
    cfg: RelationalScorerConfig,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    correlation_loss = -cross_sectional_correlation(prediction, target_rank).mean()
    regression_loss = nn.functional.smooth_l1_loss(
        torch.tanh(prediction),
        target_rank,
    )
    tail_loss = topk_pairwise_loss(prediction, target_rank, cfg.topk)
    total = (
        correlation_loss
        + cfg.regression_weight * regression_loss
        + cfg.topk_loss_weight * tail_loss
    )
    return total, {
        "correlation_loss": correlation_loss,
        "regression_loss": regression_loss,
        "topk_loss": tail_loss,
    }


def checkpoint_selection_score(
    metrics: dict[str, float],
    cfg: RelationalScorerConfig,
) -> float:
    return float(
        metrics["rank_ic_mean"]
        + cfg.checkpoint_spread_weight
        * metrics["after_cost_top_bottom_spread_mean"]
        + cfg.checkpoint_positive_weight
        * (metrics["top_bottom_positive_fraction"] - 0.5)
        - cfg.checkpoint_turnover_weight * metrics["mean_one_way_turnover"]
    )


def _predict(
    model: RelationalStockScorer,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for sequences, static_features, relation_weights, _, _ in loader:
            outputs.append(
                model(
                    sequences.to(device),
                    static_features.to(device),
                    relation_weights.to(device),
                )
                .cpu()
                .numpy()
            )
    return np.concatenate(outputs, axis=0).astype(np.float32)


def train_relational_model(
    train_dataset: RelationalDateDataset,
    validation_dataset: RelationalDateDataset,
    validation_split: dict[str, np.ndarray],
    cfg: RelationalScorerConfig,
) -> tuple[RelationalStockScorer, np.ndarray, list[dict[str, float]]]:
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    temporal_dataset = train_dataset.temporal_dataset
    model = RelationalStockScorer(
        sequence_feature_dim=temporal_dataset.sequence_features.shape[-1],
        static_feature_dim=temporal_dataset.static_features.shape[-1],
        cfg=cfg,
    ).to(device)
    generator = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_dates,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=cfg.batch_dates,
        shuffle=False,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    horizon = int(np.asarray(validation_split["horizon"]).item())
    best_score = -np.inf
    best_state: dict[str, torch.Tensor] | None = None
    best_scores: np.ndarray | None = None
    stale_epochs = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        totals = {"loss": 0.0, "correlation_loss": 0.0, "regression_loss": 0.0, "topk_loss": 0.0}
        date_count = 0
        for sequences, static_features, relation_weights, target_rank, _ in train_loader:
            sequences = sequences.to(device)
            static_features = static_features.to(device)
            relation_weights = relation_weights.to(device)
            target_rank = target_rank.to(device)
            prediction = model(sequences, static_features, relation_weights)
            loss, components = relational_ranking_loss(prediction, target_rank, cfg)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            batch_dates = len(sequences)
            date_count += batch_dates
            totals["loss"] += float(loss.detach().cpu()) * batch_dates
            for key, value in components.items():
                totals[key] += float(value.detach().cpu()) * batch_dates

        validation_scores = _predict(model, validation_loader, device)
        metrics, _ = evaluate_scores(
            validation_scores,
            validation_split["y_return"],
            validation_split["timestamps"],
            horizon=horizon,
            topk=cfg.topk,
            one_way_cost_bps=cfg.one_way_cost_bps,
        )
        selection_score = checkpoint_selection_score(metrics, cfg)
        record = {
            "epoch": epoch,
            **{key: value / max(date_count, 1) for key, value in totals.items()},
            "validation_rank_ic": metrics["rank_ic_mean"],
            "validation_after_cost_spread": metrics[
                "after_cost_top_bottom_spread_mean"
            ],
            "validation_positive_fraction": metrics[
                "top_bottom_positive_fraction"
            ],
            "validation_turnover": metrics["mean_one_way_turnover"],
            "validation_selection_score": selection_score,
        }
        history.append(record)
        print(
            f"rsr_lite epoch={epoch} loss={record['loss']:.4f} "
            f"rank_ic={record['validation_rank_ic']:.4f} "
            f"spread={record['validation_after_cost_spread']:.4f} "
            f"selection={selection_score:.4f}",
            flush=True,
        )
        if selection_score > best_score + 1e-6:
            best_score = selection_score
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_scores = validation_scores
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= cfg.patience:
                break

    if best_state is None or best_scores is None:
        raise RuntimeError("Relational scorer did not produce a checkpoint.")
    model.load_state_dict(best_state)
    return model, best_scores, history


def _build_f3_static_features(frame: pd.DataFrame) -> tuple[np.ndarray, list[int]]:
    indices = _asset_indices(frame.columns)
    return (
        build_f3_features(
            _matrix(frame, indices, "close"),
            _matrix(frame, indices, "high"),
            _matrix(frame, indices, "low"),
            _matrix(frame, indices, "volume"),
            frame["macro_^GSPC_close"].to_numpy(dtype=np.float64),
            frame["macro_^VIX_close"].to_numpy(dtype=np.float64),
            frame["macro_^TNX_close"].to_numpy(dtype=np.float64),
        ),
        indices,
    )


@torch.no_grad()
def predict_relational_full(
    model: RelationalStockScorer,
    sequence_features: np.ndarray,
    static_features: np.ndarray,
    relation_weights: np.ndarray,
    cfg: RelationalScorerConfig,
    batch_dates: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    available = np.zeros(static_features.shape[0], dtype=bool)
    for index in range(cfg.sequence_length - 1, static_features.shape[0]):
        available[index] = (
            np.isfinite(static_features[index]).all()
            and np.isfinite(
                sequence_features[index - cfg.sequence_length + 1 : index + 1]
            ).all()
            and np.any(np.abs(relation_weights[index]) > 0.0)
        )
    indices = np.flatnonzero(available)
    output = np.zeros(static_features.shape[:2], dtype=np.float32)
    device = next(model.parameters()).device
    model.eval()
    step = int(batch_dates or cfg.batch_dates)
    for start in range(0, len(indices), step):
        batch_indices = indices[start : start + step]
        sequences = np.stack(
            [
                np.transpose(
                    sequence_features[
                        index - cfg.sequence_length + 1 : index + 1
                    ],
                    (1, 0, 2),
                )
                for index in batch_indices
            ],
            axis=0,
        ).astype(np.float32)
        output[batch_indices] = (
            model(
                torch.from_numpy(sequences).to(device),
                torch.from_numpy(static_features[batch_indices].astype(np.float32)).to(
                    device
                ),
                torch.from_numpy(relation_weights[batch_indices].astype(np.float32)).to(
                    device
                ),
            )
            .cpu()
            .numpy()
        )
    return output, available


def _rank_or_zero(scores: np.ndarray, available: np.ndarray) -> np.ndarray:
    ranked = np.zeros_like(scores, dtype=np.float32)
    if np.any(available):
        ranked[available] = cross_sectional_rank(scores[available])
    return ranked


def _plot(
    metrics: pd.DataFrame,
    daily_by_model: dict[str, pd.DataFrame],
    history: list[dict[str, float]],
    out_dir: Path,
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(out_dir / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
    for model_name, daily in daily_by_model.items():
        axes[0].plot(
            pd.to_datetime(daily["timestamp"]),
            daily["rank_ic"].rolling(20, min_periods=5).mean(),
            label=model_name,
        )
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_title("2024 Validation: 20-Day Rolling RankIC")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    history_frame = pd.DataFrame(history)
    axes[1].plot(history_frame["epoch"], history_frame["validation_rank_ic"])
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_title("RSR-lite Validation RankIC by Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.25)
    figure.savefig(out_dir / "rsr_lite_rank_ic.png", dpi=170)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    axes[0].bar(metrics["model"], metrics["rank_ic_mean"])
    axes[0].set_title("Mean RankIC")
    axes[0].tick_params(axis="x", rotation=22)
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(metrics["model"], metrics["after_cost_top_bottom_spread_mean"])
    axes[1].set_title("After-Cost Top-Bottom Spread")
    axes[1].tick_params(axis="x", rotation=22)
    axes[1].grid(axis="y", alpha=0.25)
    figure.savefig(out_dir / "rsr_lite_metrics.png", dpi=170)
    plt.close(figure)


def run_relational_scorer(
    source_dir: Path,
    f3_data_dir: Path,
    out_dir: Path,
    cfg: RelationalScorerConfig,
    export_score_path: Path | None = None,
) -> dict[str, Any]:
    master = pd.read_csv(source_dir / "all_data.csv")
    close = _matrix(master, _asset_indices(master.columns), "close")
    relation_weights = build_rolling_correlation_relations(
        close,
        relation_window=cfg.relation_window,
        relation_topk=cfg.relation_topk,
    )
    sequence_features, master_timestamps = build_temporal_sequence_features(master)
    train_split = load_scorer_split(f3_data_dir / "train.npz")
    validation_split = load_scorer_split(f3_data_dir / "valid.npz")
    train_temporal = TemporalDateDataset(
        sequence_features,
        master_timestamps,
        train_split,
        sequence_length=cfg.sequence_length,
    )
    validation_temporal = TemporalDateDataset(
        sequence_features,
        master_timestamps,
        validation_split,
        sequence_length=cfg.sequence_length,
    )
    train_dataset = RelationalDateDataset(
        train_temporal,
        relation_weights,
        train_split["y_return"],
    )
    validation_dataset = RelationalDateDataset(
        validation_temporal,
        relation_weights,
        validation_split["y_return"],
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    ridge_f3, ridge_f3_scores = train_ridge(
        train_split,
        validation_split,
        alpha=cfg.ridge_alpha,
        target_key="y_rank",
    )
    model, validation_scores, history = train_relational_model(
        train_dataset,
        validation_dataset,
        validation_split,
        cfg,
    )

    horizon = int(np.asarray(validation_split["horizon"]).item())
    metrics_by_model: dict[str, dict[str, float]] = {}
    daily_by_model: dict[str, pd.DataFrame] = {}
    for model_name, scores in {
        "ridge_f3": ridge_f3_scores,
        "rsr_lite": validation_scores,
    }.items():
        metrics, daily = evaluate_scores(
            scores,
            validation_split["y_return"],
            validation_split["timestamps"],
            horizon=horizon,
            topk=cfg.topk,
            one_way_cost_bps=cfg.one_way_cost_bps,
        )
        metrics_by_model[model_name] = metrics
        daily_by_model[model_name] = daily

    joblib.dump(ridge_f3, out_dir / "ridge_f3_reference.joblib")
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_name": "rsr_lite",
            "config": asdict(cfg),
            "sequence_feature_names": SEQUENCE_FEATURE_NAMES,
            "static_feature_names": train_split["feature_names"].tolist(),
        },
        out_dir / "rsr_lite.pt",
    )
    for model_name, daily in daily_by_model.items():
        daily.to_csv(out_dir / f"{model_name}_validation_daily.csv", index=False)
        _monthly_rank_ic(daily).to_csv(
            out_dir / f"{model_name}_validation_monthly.csv",
            index=False,
        )
    pd.DataFrame(history).to_csv(out_dir / "rsr_lite_training_history.csv", index=False)
    metrics_frame = pd.DataFrame(
        [{"model": name, **metrics} for name, metrics in metrics_by_model.items()]
    ).sort_values("rank_ic_mean", ascending=False)
    metrics_frame.to_csv(out_dir / "relational_scorer_summary.csv", index=False)
    _plot(metrics_frame, daily_by_model, history, out_dir)

    export_summary: dict[str, Any] | None = None
    if export_score_path is not None:
        static_features, static_indices = _build_f3_static_features(master)
        if static_indices != _asset_indices(master.columns):
            raise ValueError("Static and temporal asset indices do not align.")
        raw_scores, available = predict_relational_full(
            model,
            sequence_features,
            static_features,
            relation_weights,
            cfg,
        )
        ranked_scores = _rank_or_zero(raw_scores, available)
        ppo_close_columns = sorted(
            column
            for column in master.columns
            if column.startswith("asset_") and column.endswith("_close")
        )
        ppo_asset_indices = np.asarray(
            [int(column.split("_")[1]) for column in ppo_close_columns],
            dtype=np.int32,
        )
        timestamps = (
            pd.to_datetime(master["timestamp"], errors="raise")
            .dt.strftime("%Y-%m-%d")
            .to_numpy(dtype="U10")
        )
        export_score_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            export_score_path,
            timestamps=timestamps,
            rsr_lite=ranked_scores[:, ppo_asset_indices],
            rsr_lite_raw=raw_scores[:, ppo_asset_indices],
            rsr_lite_available=available,
            ppo_asset_indices=ppo_asset_indices,
        )
        export_summary = {
            "out_path": str(export_score_path),
            "rows": int(len(timestamps)),
            "assets": int(ranked_scores.shape[1]),
            "available_rows": int(available.sum()),
            "first_available_date": str(timestamps[np.flatnonzero(available)[0]]),
            "score_key": "rsr_lite",
            "no_lookahead": (
                "Scores use F3 features, temporal windows, and rolling-correlation "
                "relations ending at the current date. Use selection_score_lag=1 "
                "when feeding this bundle to PPO."
            ),
        }
        export_score_path.with_suffix(".json").write_text(
            json.dumps(export_summary, indent=2),
            encoding="utf-8",
        )

    summary = {
        "source_dir": str(source_dir),
        "f3_data_dir": str(f3_data_dir),
        "validation_period": "2024",
        "test_evaluated": False,
        "config": asdict(cfg),
        "models": metrics_by_model,
        "export": export_summary,
    }
    (out_dir / "relational_scorer_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an RSR-lite scorer ablation.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("data/market_2015_2025"),
    )
    parser.add_argument(
        "--f3-data-dir",
        type=Path,
        default=Path("data/scorer_f3"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/scorer_relational_ablation"),
    )
    parser.add_argument(
        "--export-score-path",
        type=Path,
        default=Path("data/ppo_selection_scores_rsr_lite.npz"),
    )
    parser.add_argument("--seed", type=int, default=RelationalScorerConfig.seed)
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=RelationalScorerConfig.max_epochs,
    )
    parser.add_argument("--patience", type=int, default=RelationalScorerConfig.patience)
    parser.add_argument(
        "--relation-window",
        type=int,
        default=RelationalScorerConfig.relation_window,
    )
    parser.add_argument(
        "--relation-topk",
        type=int,
        default=RelationalScorerConfig.relation_topk,
    )
    parser.add_argument("--device", default=RelationalScorerConfig.device)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = RelationalScorerConfig(
        seed=args.seed,
        max_epochs=args.max_epochs,
        patience=args.patience,
        relation_window=args.relation_window,
        relation_topk=args.relation_topk,
        device=args.device,
    )
    summary = run_relational_scorer(
        args.source_dir,
        args.f3_data_dir,
        args.out_dir,
        cfg,
        export_score_path=args.export_score_path,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
