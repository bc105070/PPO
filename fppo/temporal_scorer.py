from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .models import PatchTST
from .prepare_scorer_data import _asset_indices, _matrix, cross_sectional_rank
from .supervised_scorer import (
    _monthly_rank_ic,
    evaluate_scores,
    load_scorer_split,
    set_seed,
    train_ridge,
)
from .tree_scorer_ablation import rank_blend


SEQUENCE_FEATURE_NAMES = [
    "return_1d_rank",
    "intraday_range_rank",
    "close_open_return_rank",
    "log_volume_change_rank",
    "market_return_shock",
]


@dataclass(frozen=True)
class TemporalScorerConfig:
    seed: int = 42
    sequence_length: int = 60
    patch_len: int = 5
    d_model: int = 32
    n_heads: int = 4
    n_layers: int = 1
    tcn_channels: int = 32
    head_hidden: int = 32
    dropout: float = 0.1
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    batch_dates: int = 16
    max_epochs: int = 30
    patience: int = 6
    regression_weight: float = 0.2
    topk: int = 5
    one_way_cost_bps: float = 10.0
    ridge_alpha: float = 10.0
    ensemble_ridge_weight: float = 0.5
    device: str = "cpu"


def _rolling_std_1d(values: np.ndarray, window: int) -> np.ndarray:
    return (
        pd.Series(values, dtype=np.float64)
        .rolling(window=window, min_periods=window)
        .std(ddof=0)
        .to_numpy(dtype=np.float64)
    )


def build_temporal_sequence_features(
    frame: pd.DataFrame,
    market_column: str = "macro_^GSPC_close",
) -> tuple[np.ndarray, np.ndarray]:
    """Build bounded causal sequence features as [time, asset, feature]."""
    if "timestamp" not in frame.columns:
        raise ValueError("Expected a timestamp column.")
    if market_column not in frame.columns:
        raise ValueError(f"Expected market column {market_column}.")

    timestamps = pd.to_datetime(frame["timestamp"], errors="raise")
    if not timestamps.is_monotonic_increasing or timestamps.duplicated().any():
        raise ValueError("Input timestamps must be sorted and unique.")

    indices = _asset_indices(frame.columns)
    open_price = _matrix(frame, indices, "open")
    high = _matrix(frame, indices, "high")
    low = _matrix(frame, indices, "low")
    close = _matrix(frame, indices, "close")
    volume = _matrix(frame, indices, "volume")

    returns = np.full_like(close, np.nan, dtype=np.float64)
    returns[1:] = close[1:] / close[:-1] - 1.0
    intraday_range = (high - low) / np.maximum(close, 1e-12)
    close_open_return = close / np.maximum(open_price, 1e-12) - 1.0
    log_volume = np.log1p(np.maximum(volume, 0.0))
    volume_change = np.full_like(log_volume, np.nan, dtype=np.float64)
    volume_change[1:] = log_volume[1:] - log_volume[:-1]

    market_close = frame[market_column].to_numpy(dtype=np.float64)
    market_return = np.full(len(frame), np.nan, dtype=np.float64)
    market_return[1:] = market_close[1:] / market_close[:-1] - 1.0
    market_volatility = _rolling_std_1d(market_return, window=20)
    market_shock = np.divide(
        market_return,
        market_volatility,
        out=np.full_like(market_return, np.nan),
        where=market_volatility > 1e-12,
    )
    market_shock = np.clip(market_shock, -3.0, 3.0) / 3.0
    market_feature = np.broadcast_to(market_shock[:, None], close.shape)

    features = np.stack(
        [
            cross_sectional_rank(returns),
            cross_sectional_rank(intraday_range),
            cross_sectional_rank(close_open_return),
            cross_sectional_rank(volume_change),
            market_feature,
        ],
        axis=-1,
    ).astype(np.float32)
    return features, timestamps.dt.strftime("%Y-%m-%d").to_numpy(dtype="U10")


class TemporalDateDataset(Dataset):
    def __init__(
        self,
        sequence_features: np.ndarray,
        master_timestamps: np.ndarray,
        split: dict[str, np.ndarray],
        sequence_length: int,
    ):
        self.sequence_features = sequence_features
        self.sequence_length = int(sequence_length)
        timestamp_to_index = {
            str(timestamp): index for index, timestamp in enumerate(master_timestamps)
        }
        try:
            self.row_indices = np.asarray(
                [timestamp_to_index[str(timestamp)] for timestamp in split["timestamps"]],
                dtype=np.int64,
            )
        except KeyError as exc:
            raise ValueError(f"Split timestamp is missing from master data: {exc}") from exc
        if np.any(self.row_indices < self.sequence_length - 1):
            raise ValueError("A split row does not have enough causal sequence history.")

        self.static_features = split["X"].astype(np.float32)
        self.targets = split["y_rank"].astype(np.float32)
        for row_index in self.row_indices:
            window = sequence_features[
                row_index - self.sequence_length + 1 : row_index + 1
            ]
            if not np.isfinite(window).all():
                raise ValueError(
                    f"Non-finite temporal feature in causal window ending at row {row_index}."
                )

    def __len__(self) -> int:
        return len(self.row_indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row_index = int(self.row_indices[index])
        window = self.sequence_features[
            row_index - self.sequence_length + 1 : row_index + 1
        ]
        # [time, asset, feature] -> [asset, time, feature]
        sequences = np.transpose(window, (1, 0, 2)).copy()
        return (
            torch.from_numpy(sequences),
            torch.from_numpy(self.static_features[index]),
            torch.from_numpy(self.targets[index]),
        )


class SmallTCNEncoder(nn.Module):
    def __init__(self, input_dim: int, channels: int, dropout: float):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(input_dim, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, dilation=2, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x.transpose(1, 2)).squeeze(-1)


class ModernTCNBlock(nn.Module):
    """Depthwise large-kernel residual block for causal-window feature encoding."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ):
        super().__init__()
        if kernel_size <= 1 or kernel_size % 2 == 0:
            raise ValueError("ModernTCN kernel_size must be an odd integer greater than one.")
        padding = dilation * (kernel_size - 1) // 2
        expanded = 2 * channels
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=channels,
        )
        self.norm = nn.BatchNorm1d(channels)
        self.expand = nn.Conv1d(channels, expanded, kernel_size=1)
        self.project = nn.Conv1d(expanded, channels, kernel_size=1)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.depthwise(x)
        x = self.norm(x)
        x = self.expand(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.project(x)
        return self.activation(residual + x)


class ModernTCNEncoder(nn.Module):
    """Compact ModernTCN-style encoder kept within the existing TCN budget."""

    def __init__(
        self,
        input_dim: int,
        channels: int,
        dropout: float,
        kernel_size: int = 7,
        dilations: tuple[int, ...] = (1, 2, 4),
    ):
        super().__init__()
        if not dilations or any(dilation <= 0 for dilation in dilations):
            raise ValueError("ModernTCN dilations must contain positive integers.")
        self.stem = nn.Conv1d(input_dim, channels, kernel_size=1)
        self.blocks = nn.Sequential(
            *[
                ModernTCNBlock(
                    channels=channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
                for dilation in dilations
            ]
        )
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.stem(x.transpose(1, 2))
        return self.pool(self.blocks(encoded)).squeeze(-1)


class TemporalStockScorer(nn.Module):
    def __init__(
        self,
        encoder_type: Literal["patchtst", "tcn"],
        sequence_feature_dim: int,
        static_feature_dim: int,
        cfg: TemporalScorerConfig,
    ):
        super().__init__()
        self.encoder_type = encoder_type
        self.static_feature_dim = int(static_feature_dim)
        if encoder_type == "patchtst":
            self.encoder = PatchTST(
                D_MODEL=cfg.d_model,
                PATCH_LEN=cfg.patch_len,
                N_HEADS=cfg.n_heads,
                N_LAYERS=cfg.n_layers,
            )
            encoder_dim = cfg.d_model
        elif encoder_type == "tcn":
            self.encoder = SmallTCNEncoder(
                input_dim=sequence_feature_dim,
                channels=cfg.tcn_channels,
                dropout=cfg.dropout,
            )
            encoder_dim = cfg.tcn_channels
        else:
            raise ValueError(f"Unsupported encoder type: {encoder_type}")

        self.head = nn.Sequential(
            nn.Linear(encoder_dim + self.static_feature_dim, cfg.head_hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.head_hidden, 1),
        )

    def forward(
        self,
        sequences: torch.Tensor,
        static_features: torch.Tensor,
    ) -> torch.Tensor:
        if sequences.ndim != 4:
            raise ValueError("Expected sequences [batch, asset, time, feature].")
        batch_size, asset_count, sequence_length, feature_dim = sequences.shape
        flattened = sequences.reshape(
            batch_size * asset_count,
            sequence_length,
            feature_dim,
        )
        encoded = self.encoder(flattened)
        if self.static_feature_dim:
            static_flat = static_features.reshape(batch_size * asset_count, -1)
            encoded = torch.cat([encoded, static_flat], dim=-1)
        scores = self.head(encoded).reshape(batch_size, asset_count)
        return scores


def cross_sectional_correlation(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    prediction_centered = prediction - prediction.mean(dim=1, keepdim=True)
    target_centered = target - target.mean(dim=1, keepdim=True)
    numerator = (prediction_centered * target_centered).sum(dim=1)
    denominator = torch.sqrt(
        prediction_centered.square().sum(dim=1)
        * target_centered.square().sum(dim=1)
    ).clamp_min(1e-8)
    return numerator / denominator


def ranking_loss(
    prediction: torch.Tensor,
    target_rank: torch.Tensor,
    regression_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    correlation = cross_sectional_correlation(prediction, target_rank)
    correlation_loss = -correlation.mean()
    regression_loss = nn.functional.smooth_l1_loss(
        torch.tanh(prediction),
        target_rank,
    )
    loss = correlation_loss + float(regression_weight) * regression_loss
    return loss, correlation_loss, regression_loss


def _predict(
    model: TemporalStockScorer,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for sequences, static_features, _ in loader:
            scores = model(
                sequences.to(device),
                static_features.to(device),
            )
            outputs.append(scores.cpu().numpy())
    return np.concatenate(outputs, axis=0).astype(np.float32)


def train_temporal_model(
    train_dataset: TemporalDateDataset,
    validation_dataset: TemporalDateDataset,
    validation_split: dict[str, np.ndarray],
    encoder_type: Literal["patchtst", "tcn"],
    use_static_features: bool,
    cfg: TemporalScorerConfig,
) -> tuple[TemporalStockScorer, np.ndarray, list[dict[str, float]]]:
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    static_dim = (
        int(train_dataset.static_features.shape[-1]) if use_static_features else 0
    )
    model = TemporalStockScorer(
        encoder_type=encoder_type,
        sequence_feature_dim=int(train_dataset.sequence_features.shape[-1]),
        static_feature_dim=static_dim,
        cfg=cfg,
    ).to(device)

    train_generator = torch.Generator()
    train_generator.manual_seed(cfg.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_dates,
        shuffle=True,
        generator=train_generator,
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

    best_rank_ic = -np.inf
    best_state: dict[str, torch.Tensor] | None = None
    best_scores: np.ndarray | None = None
    stale_epochs = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        total_loss = 0.0
        total_correlation_loss = 0.0
        total_regression_loss = 0.0
        total_dates = 0
        for sequences, static_features, target_rank in train_loader:
            sequences = sequences.to(device)
            static_features = static_features.to(device)
            target_rank = target_rank.to(device)
            if not use_static_features:
                static_features = static_features[..., :0]
            prediction = model(sequences, static_features)
            loss, correlation_loss, regression_loss = ranking_loss(
                prediction,
                target_rank,
                regression_weight=cfg.regression_weight,
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            batch_dates = len(sequences)
            total_dates += batch_dates
            total_loss += float(loss.detach().cpu()) * batch_dates
            total_correlation_loss += (
                float(correlation_loss.detach().cpu()) * batch_dates
            )
            total_regression_loss += (
                float(regression_loss.detach().cpu()) * batch_dates
            )

        validation_scores = _predict(model, validation_loader, device)
        metrics, _ = evaluate_scores(
            validation_scores,
            validation_split["y_return"],
            validation_split["timestamps"],
            horizon=int(np.asarray(validation_split["horizon"]).item()),
            topk=cfg.topk,
            one_way_cost_bps=cfg.one_way_cost_bps,
        )
        rank_ic = metrics["rank_ic_mean"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / total_dates,
                "train_correlation_loss": total_correlation_loss / total_dates,
                "train_regression_loss": total_regression_loss / total_dates,
                "validation_rank_ic": rank_ic,
                "validation_after_cost_spread": metrics[
                    "after_cost_top_bottom_spread_mean"
                ],
            }
        )
        print(
            f"{encoder_type} static={use_static_features} epoch={epoch} "
            f"loss={total_loss / total_dates:.4f} "
            f"valid_rank_ic={rank_ic:.4f}",
            flush=True,
        )

        if rank_ic > best_rank_ic + 1e-6:
            best_rank_ic = rank_ic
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
        raise RuntimeError("Temporal scorer training did not produce a checkpoint.")
    model.load_state_dict(best_state)
    return model, best_scores, history


def _plot_results(
    metrics_frame: pd.DataFrame,
    daily_by_model: dict[str, pd.DataFrame],
    history_by_model: dict[str, list[dict[str, float]]],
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

    for name, history in history_by_model.items():
        history_frame = pd.DataFrame(history)
        axes[1].plot(
            history_frame["epoch"],
            history_frame["validation_rank_ic"],
            label=name,
        )
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_title("Validation RankIC by Training Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    figure.savefig(out_dir / "temporal_scorer_rank_ic.png", dpi=170)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    axes[0].bar(metrics_frame["model"], metrics_frame["rank_ic_mean"])
    axes[0].set_title("Mean RankIC")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(
        metrics_frame["model"],
        metrics_frame["after_cost_top_bottom_spread_mean"],
        label="After-cost spread",
    )
    axes[1].set_title("After-Cost Top-Bottom Spread")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(axis="y", alpha=0.25)
    figure.savefig(out_dir / "temporal_scorer_metrics.png", dpi=170)
    plt.close(figure)


def run_temporal_scorer_ablation(
    source_dir: Path,
    scorer_data_dir: Path,
    out_dir: Path,
    cfg: TemporalScorerConfig,
    model_names: tuple[str, ...] = ("patchtst_only", "patchtst_f2", "tcn_f2"),
) -> dict:
    master = pd.read_csv(source_dir / "all_data.csv")
    sequence_features, master_timestamps = build_temporal_sequence_features(master)
    train_split = load_scorer_split(scorer_data_dir / "train.npz")
    validation_split = load_scorer_split(scorer_data_dir / "valid.npz")
    train_dataset = TemporalDateDataset(
        sequence_features,
        master_timestamps,
        train_split,
        sequence_length=cfg.sequence_length,
    )
    validation_dataset = TemporalDateDataset(
        sequence_features,
        master_timestamps,
        validation_split,
        sequence_length=cfg.sequence_length,
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    ridge, ridge_scores = train_ridge(
        train_split,
        validation_split,
        alpha=cfg.ridge_alpha,
        target_key="y_rank",
    )
    available_model_specs = {
        "patchtst_only": ("patchtst", False),
        "patchtst_f2": ("patchtst", True),
        "tcn_f2": ("tcn", True),
    }
    unknown_models = sorted(set(model_names) - set(available_model_specs))
    if unknown_models:
        raise ValueError(f"Unknown temporal scorer models: {unknown_models}")
    if not model_names:
        raise ValueError("At least one temporal scorer model must be selected.")
    model_specs = {
        model_name: available_model_specs[model_name] for model_name in model_names
    }
    trained_models: dict[str, TemporalStockScorer] = {}
    scores_by_model: dict[str, np.ndarray] = {"ridge": ridge_scores}
    history_by_model: dict[str, list[dict[str, float]]] = {}
    for model_name, (encoder_type, use_static) in model_specs.items():
        model, scores, history = train_temporal_model(
            train_dataset,
            validation_dataset,
            validation_split,
            encoder_type=encoder_type,
            use_static_features=use_static,
            cfg=cfg,
        )
        trained_models[model_name] = model
        scores_by_model[model_name] = scores
        history_by_model[model_name] = history

    metrics_by_model: dict[str, dict[str, float]] = {}
    daily_by_model: dict[str, pd.DataFrame] = {}
    horizon = int(np.asarray(validation_split["horizon"]).item())
    for model_name, scores in scores_by_model.items():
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

    best_temporal = max(
        model_specs,
        key=lambda name: metrics_by_model[name]["rank_ic_mean"],
    )
    ensemble_name = f"ridge_{best_temporal}_ensemble"
    ensemble_scores = rank_blend(
        ridge_scores,
        scores_by_model[best_temporal],
        ridge_weight=cfg.ensemble_ridge_weight,
    )
    ensemble_metrics, ensemble_daily = evaluate_scores(
        ensemble_scores,
        validation_split["y_return"],
        validation_split["timestamps"],
        horizon=horizon,
        topk=cfg.topk,
        one_way_cost_bps=cfg.one_way_cost_bps,
    )
    metrics_by_model[ensemble_name] = ensemble_metrics
    daily_by_model[ensemble_name] = ensemble_daily

    torch.save(
        {
            "model_type": "ridge",
            "model": ridge,
        },
        out_dir / "ridge_reference.pt",
    )
    for model_name, model in trained_models.items():
        torch.save(
            {
                "model_state": model.state_dict(),
                "model_name": model_name,
                "config": asdict(cfg),
                "sequence_feature_names": SEQUENCE_FEATURE_NAMES,
                "static_feature_names": train_split["feature_names"].tolist(),
            },
            out_dir / f"{model_name}.pt",
        )
    for model_name, daily in daily_by_model.items():
        daily.to_csv(out_dir / f"{model_name}_validation_daily.csv", index=False)
        _monthly_rank_ic(daily).to_csv(
            out_dir / f"{model_name}_validation_monthly.csv",
            index=False,
        )
    for model_name, history in history_by_model.items():
        pd.DataFrame(history).to_csv(
            out_dir / f"{model_name}_training_history.csv",
            index=False,
        )

    metrics_frame = pd.DataFrame(
        [{"model": name, **metrics} for name, metrics in metrics_by_model.items()]
    ).sort_values("rank_ic_mean", ascending=False)
    metrics_frame.to_csv(out_dir / "temporal_scorer_summary.csv", index=False)
    _plot_results(metrics_frame, daily_by_model, history_by_model, out_dir)

    summary = {
        "source_dir": str(source_dir),
        "scorer_data_dir": str(scorer_data_dir),
        "validation_period": "2024",
        "test_evaluated": False,
        "sequence_features": SEQUENCE_FEATURE_NAMES,
        "trained_models": list(model_names),
        "config": asdict(cfg),
        "best_temporal_by_rank_ic": best_temporal,
        "ensemble_model": ensemble_name,
        "models": metrics_by_model,
    }
    (out_dir / "temporal_scorer_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare temporal stock scorers.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("data/market_2015_2025"),
    )
    parser.add_argument(
        "--scorer-data-dir",
        type=Path,
        default=Path("data/scorer_f2_selected"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/scorer_temporal_ablation"),
    )
    parser.add_argument("--seed", type=int, default=TemporalScorerConfig.seed)
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=TemporalScorerConfig.sequence_length,
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=TemporalScorerConfig.max_epochs,
    )
    parser.add_argument("--patience", type=int, default=TemporalScorerConfig.patience)
    parser.add_argument("--device", default=TemporalScorerConfig.device)
    parser.add_argument(
        "--models",
        default="patchtst_only,patchtst_f2,tcn_f2",
        help="Comma-separated subset of patchtst_only, patchtst_f2, and tcn_f2.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TemporalScorerConfig(
        seed=args.seed,
        sequence_length=args.sequence_length,
        max_epochs=args.max_epochs,
        patience=args.patience,
        device=args.device,
    )
    summary = run_temporal_scorer_ablation(
        args.source_dir,
        args.scorer_data_dir,
        args.out_dir,
        cfg,
        model_names=tuple(
            model_name.strip()
            for model_name in args.models.split(",")
            if model_name.strip()
        ),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
