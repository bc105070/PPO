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

from .supervised_scorer import (
    _monthly_rank_ic,
    evaluate_scores,
    load_scorer_split,
    set_seed,
    train_ridge,
)
from .temporal_scorer import (
    ModernTCNEncoder,
    SmallTCNEncoder,
    TemporalDateDataset,
    build_temporal_sequence_features,
    cross_sectional_correlation,
)
from .prepare_scorer_data import _rolling_zscore_1d


@dataclass(frozen=True)
class AdvancedScorerConfig:
    seed: int = 42
    sequence_length: int = 60
    tcn_channels: int = 24
    model_dim: int = 32
    attention_heads: int = 4
    dropout: float = 0.15
    learning_rate: float = 2e-4
    weight_decay: float = 5e-4
    batch_dates: int = 16
    max_epochs: int = 30
    patience: int = 7
    regression_weight: float = 0.2
    topk_loss_weight: float = 0.5
    portfolio_loss_weight: float = 10.0
    portfolio_temperature: float = 0.1
    checkpoint_spread_weight: float = 4.0
    checkpoint_positive_weight: float = 0.02
    checkpoint_turnover_weight: float = 0.005
    residual_scale: float = 0.5
    modern_tcn_kernel_size: int = 7
    monitor_patience: int = 5
    topk: int = 5
    one_way_cost_bps: float = 10.0
    ridge_alpha: float = 10.0
    device: str = "cpu"


class AnchoredDateDataset(Dataset):
    def __init__(
        self,
        temporal_dataset: TemporalDateDataset,
        baseline_scores: np.ndarray,
        forward_returns: np.ndarray | None = None,
        market_states: np.ndarray | None = None,
    ):
        if baseline_scores.shape != temporal_dataset.targets.shape:
            raise ValueError("Baseline scores must align with date/asset targets.")
        if forward_returns is None:
            forward_returns = np.zeros_like(temporal_dataset.targets)
        if forward_returns.shape != temporal_dataset.targets.shape:
            raise ValueError("Forward returns must align with date/asset targets.")
        self.temporal_dataset = temporal_dataset
        self.baseline_scores = baseline_scores.astype(np.float32)
        self.forward_returns = forward_returns.astype(np.float32)
        if market_states is not None:
            if market_states.ndim != 2 or market_states.shape[0] != len(temporal_dataset):
                raise ValueError("Market states must be [date, feature] and align with the dataset.")
            if not np.isfinite(market_states).all():
                raise ValueError("Market states must be finite.")
            self.market_states = market_states.astype(np.float32)
        else:
            self.market_states = None

    def __len__(self) -> int:
        return len(self.temporal_dataset)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ] | tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        sequences, static_features, targets = self.temporal_dataset[index]
        values = (
            sequences,
            static_features,
            torch.from_numpy(self.baseline_scores[index]),
            targets,
            torch.from_numpy(self.forward_returns[index]),
        )
        if self.market_states is None:
            return values
        return (*values, torch.from_numpy(self.market_states[index]))


class AdvancedStockScorer(nn.Module):
    def __init__(
        self,
        sequence_feature_dim: int,
        static_feature_dim: int,
        use_attention: bool,
        anchored: bool,
        cfg: AdvancedScorerConfig,
        encoder_type: str = "small_tcn",
        use_market_gate: bool = False,
        market_state_dim: int = 1,
    ):
        super().__init__()
        self.use_attention = bool(use_attention)
        self.anchored = bool(anchored)
        self.use_market_gate = bool(use_market_gate)
        self.residual_scale = float(cfg.residual_scale)
        if encoder_type == "small_tcn":
            self.encoder = SmallTCNEncoder(
                input_dim=sequence_feature_dim,
                channels=cfg.tcn_channels,
                dropout=cfg.dropout,
            )
        elif encoder_type == "modern_tcn":
            self.encoder = ModernTCNEncoder(
                input_dim=sequence_feature_dim,
                channels=cfg.tcn_channels,
                dropout=cfg.dropout,
                kernel_size=cfg.modern_tcn_kernel_size,
            )
        else:
            raise ValueError(f"Unsupported advanced scorer encoder: {encoder_type}")
        self.asset_projection = nn.Sequential(
            nn.Linear(cfg.tcn_channels + static_feature_dim, cfg.model_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
        )
        if self.use_attention:
            self.attention = nn.MultiheadAttention(
                embed_dim=cfg.model_dim,
                num_heads=cfg.attention_heads,
                dropout=cfg.dropout,
                batch_first=True,
            )
            self.attention_norm = nn.LayerNorm(cfg.model_dim)
        self.head = nn.Sequential(
            nn.Linear(cfg.model_dim, cfg.model_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.model_dim, 1),
        )
        if self.use_market_gate:
            self.market_gate = nn.Sequential(
                nn.Linear(market_state_dim, max(4, cfg.model_dim // 4)),
                nn.ReLU(),
                nn.Linear(max(4, cfg.model_dim // 4), 1),
                nn.Sigmoid(),
            )

    def forward(
        self,
        sequences: torch.Tensor,
        static_features: torch.Tensor,
        baseline_scores: torch.Tensor,
        market_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, asset_count, sequence_length, feature_dim = sequences.shape
        encoded = self.encoder(
            sequences.reshape(batch_size * asset_count, sequence_length, feature_dim)
        ).reshape(batch_size, asset_count, -1)
        representation = self.asset_projection(
            torch.cat([encoded, static_features], dim=-1)
        )
        if self.use_attention:
            attended, _ = self.attention(
                representation,
                representation,
                representation,
                need_weights=False,
            )
            representation = self.attention_norm(representation + attended)
        raw_score = self.head(representation).squeeze(-1)
        if not self.anchored:
            return raw_score
        gate = 1.0
        if self.use_market_gate:
            if market_states is None:
                raise ValueError("Market states are required when market gating is enabled.")
            gate = self.market_gate(market_states).squeeze(-1).unsqueeze(-1)
        return baseline_scores + self.residual_scale * gate * torch.tanh(raw_score)


def topk_pairwise_loss(
    prediction: torch.Tensor,
    target_rank: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """Emphasize correct separation of the future top and bottom tails."""
    asset_count = prediction.shape[1]
    k = max(1, min(int(topk), asset_count // 2))
    order = torch.argsort(target_rank, dim=1)
    bottom_indices = order[:, :k]
    top_indices = order[:, -k:]
    top_scores = torch.gather(prediction, 1, top_indices)
    bottom_scores = torch.gather(prediction, 1, bottom_indices)

    top_margin = top_scores.unsqueeze(2) - prediction.unsqueeze(1)
    bottom_margin = prediction.unsqueeze(1) - bottom_scores.unsqueeze(2)
    top_mask = torch.ones_like(top_margin, dtype=torch.bool)
    bottom_mask = torch.ones_like(bottom_margin, dtype=torch.bool)
    top_mask.scatter_(2, top_indices.unsqueeze(1).expand(-1, k, -1), False)
    bottom_mask.scatter_(2, bottom_indices.unsqueeze(1).expand(-1, k, -1), False)
    top_loss = nn.functional.softplus(-top_margin[top_mask]).mean()
    bottom_loss = nn.functional.softplus(-bottom_margin[bottom_mask]).mean()
    return 0.5 * (top_loss + bottom_loss)


def soft_portfolio_loss(
    prediction: torch.Tensor,
    forward_returns: torch.Tensor,
    temperature: float,
    one_way_cost_bps: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Optimize a differentiable long-short portfolio after trading costs."""
    temperature = max(float(temperature), 1e-4)
    long_weights = torch.softmax(prediction / temperature, dim=1)
    short_weights = torch.softmax(-prediction / temperature, dim=1)
    portfolio_weights = long_weights - short_weights
    gross_spread = torch.sum(portfolio_weights * forward_returns, dim=1)

    if len(portfolio_weights) > 1:
        one_way_turnover = 0.5 * torch.sum(
            torch.abs(portfolio_weights[1:] - portfolio_weights[:-1]),
            dim=1,
        )
        mean_turnover = one_way_turnover.mean()
    else:
        mean_turnover = prediction.new_zeros(())
    cost_rate = float(one_way_cost_bps) / 10_000.0
    net_spread = gross_spread.mean() - cost_rate * mean_turnover
    return -net_spread, {
        "soft_gross_spread": gross_spread.mean(),
        "soft_turnover": mean_turnover,
        "soft_net_spread": net_spread,
    }


def advanced_ranking_loss(
    prediction: torch.Tensor,
    target_rank: torch.Tensor,
    forward_returns: torch.Tensor,
    cfg: AdvancedScorerConfig,
    use_portfolio_objective: bool,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    correlation_loss = -cross_sectional_correlation(prediction, target_rank).mean()
    regression_loss = nn.functional.smooth_l1_loss(
        torch.tanh(prediction),
        target_rank,
    )
    topk_loss = topk_pairwise_loss(prediction, target_rank, cfg.topk)
    total = (
        correlation_loss
        + cfg.regression_weight * regression_loss
        + cfg.topk_loss_weight * topk_loss
    )
    components = {
        "correlation_loss": correlation_loss,
        "regression_loss": regression_loss,
        "topk_loss": topk_loss,
    }
    if use_portfolio_objective:
        portfolio_loss, portfolio_components = soft_portfolio_loss(
            prediction,
            forward_returns,
            temperature=cfg.portfolio_temperature,
            one_way_cost_bps=cfg.one_way_cost_bps,
        )
        total = total + cfg.portfolio_loss_weight * portfolio_loss
        components["portfolio_loss"] = portfolio_loss
        components.update(portfolio_components)
    return total, components


def checkpoint_selection_score(
    metrics: dict[str, float],
    cfg: AdvancedScorerConfig,
) -> float:
    """Balance broad ranking quality with executable tail performance."""
    return float(
        metrics["rank_ic_mean"]
        + cfg.checkpoint_spread_weight
        * metrics["after_cost_top_bottom_spread_mean"]
        + cfg.checkpoint_positive_weight
        * (metrics["top_bottom_positive_fraction"] - 0.5)
        - cfg.checkpoint_turnover_weight * metrics["mean_one_way_turnover"]
    )


def _predict(
    model: AdvancedStockScorer,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            sequences, static_features, baseline_scores, _, _, market_states = _unpack_batch(batch)
            outputs.append(
                model(
                    sequences.to(device),
                    static_features.to(device),
                    baseline_scores.to(device),
                    None if market_states is None else market_states.to(device),
                )
                .cpu()
                .numpy()
            )
    return np.concatenate(outputs, axis=0).astype(np.float32)


def _unpack_batch(
    batch: tuple[torch.Tensor, ...],
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None
]:
    if len(batch) == 5:
        sequences, static_features, baseline_scores, target_rank, forward_returns = batch
        return sequences, static_features, baseline_scores, target_rank, forward_returns, None
    if len(batch) == 6:
        sequences, static_features, baseline_scores, target_rank, forward_returns, market_states = batch
        return sequences, static_features, baseline_scores, target_rank, forward_returns, market_states
    raise ValueError(f"Unexpected advanced scorer batch with {len(batch)} tensors.")


def train_advanced_model(
    train_dataset: AnchoredDateDataset,
    validation_dataset: AnchoredDateDataset,
    validation_split: dict[str, np.ndarray],
    use_attention: bool,
    anchored: bool,
    use_portfolio_objective: bool,
    encoder_type: str,
    use_market_gate: bool,
    ridge_metrics: dict[str, float],
    monitor_path: Path | None,
    cfg: AdvancedScorerConfig,
    model_name: str,
) -> tuple[AdvancedStockScorer, np.ndarray, list[dict[str, float]]]:
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    temporal_dataset = train_dataset.temporal_dataset
    model = AdvancedStockScorer(
        sequence_feature_dim=temporal_dataset.sequence_features.shape[-1],
        static_feature_dim=temporal_dataset.static_features.shape[-1],
        use_attention=use_attention,
        anchored=anchored,
        cfg=cfg,
        encoder_type=encoder_type,
        use_market_gate=use_market_gate,
        market_state_dim=(1 if train_dataset.market_states is None else int(train_dataset.market_states.shape[-1])),
    ).to(device)
    generator = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_dates,
        # Portfolio turnover is only meaningful between chronological dates.
        shuffle=not use_portfolio_objective,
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

    best_selection_score = -np.inf
    best_state: dict[str, torch.Tensor] | None = None
    best_scores: np.ndarray | None = None
    stale_epochs = 0
    ridge_worse_streak = 0
    history: list[dict[str, float]] = []
    horizon = int(np.asarray(validation_split["horizon"]).item())

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        totals = {
            "loss": 0.0,
            "correlation_loss": 0.0,
            "regression_loss": 0.0,
            "topk_loss": 0.0,
            "portfolio_loss": 0.0,
            "soft_gross_spread": 0.0,
            "soft_turnover": 0.0,
            "soft_net_spread": 0.0,
        }
        date_count = 0
        for batch in train_loader:
            sequences, static_features, baseline_scores, target_rank, forward_returns, market_states = _unpack_batch(batch)
            sequences = sequences.to(device)
            static_features = static_features.to(device)
            baseline_scores = baseline_scores.to(device)
            target_rank = target_rank.to(device)
            forward_returns = forward_returns.to(device)
            prediction = model(
                sequences,
                static_features,
                baseline_scores,
                None if market_states is None else market_states.to(device),
            )
            loss, components = advanced_ranking_loss(
                prediction,
                target_rank,
                forward_returns,
                cfg,
                use_portfolio_objective=use_portfolio_objective,
            )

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
        rank_ic = metrics["rank_ic_mean"]
        selection_score = (
            checkpoint_selection_score(metrics, cfg)
            if use_portfolio_objective
            else rank_ic
        )
        record = {
            "epoch": epoch,
            **{key: value / date_count for key, value in totals.items()},
            "validation_rank_ic": rank_ic,
            "validation_after_cost_spread": metrics[
                "after_cost_top_bottom_spread_mean"
            ],
            "validation_positive_fraction": metrics[
                "top_bottom_positive_fraction"
            ],
            "validation_turnover": metrics["mean_one_way_turnover"],
            "validation_selection_score": selection_score,
            "delta_rank_ic_vs_ridge": rank_ic - ridge_metrics["rank_ic_mean"],
            "delta_after_cost_spread_vs_ridge": metrics["after_cost_top_bottom_spread_mean"] - ridge_metrics["after_cost_top_bottom_spread_mean"],
        }
        below_ridge = (
            record["delta_rank_ic_vs_ridge"] < 0.0
            and record["delta_after_cost_spread_vs_ridge"] < 0.0
        )
        previous_selection = history[-1]["validation_selection_score"] if history else None
        declining_selection = previous_selection is not None and selection_score < previous_selection
        ridge_worse_streak = ridge_worse_streak + 1 if below_ridge and declining_selection else 0
        record["below_ridge_both_metrics"] = float(below_ridge)
        record["declining_selection_score"] = float(declining_selection)
        record["ridge_worse_streak"] = float(ridge_worse_streak)
        record["stopped_by_ridge_monitor"] = float(ridge_worse_streak >= cfg.monitor_patience)
        history.append(record)
        if monitor_path is not None:
            pd.DataFrame(history).to_csv(monitor_path, index=False)
        print(
            f"{model_name} epoch={epoch} loss={record['loss']:.4f} "
            f"rank_ic={rank_ic:.4f} "
            f"spread={record['validation_after_cost_spread']:.4f} "
            f"selection={selection_score:.4f} "
            f"d_rankic={record['delta_rank_ic_vs_ridge']:+.4f} "
            f"d_spread={record['delta_after_cost_spread_vs_ridge']:+.4f} "
            f"worse_streak={ridge_worse_streak}",
            flush=True,
        )
        if ridge_worse_streak >= cfg.monitor_patience:
            print(
                f"{model_name} stopped_by_ridge_monitor after {ridge_worse_streak} "
                "consecutive declining epochs below Ridge on both RankIC and after-cost spread.",
                flush=True,
            )
            break
        if selection_score > best_selection_score + 1e-6:
            best_selection_score = selection_score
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
        raise RuntimeError(f"{model_name} did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    return model, best_scores, history


def _aligned_temporal_dataset(
    sequence_features: np.ndarray,
    master_timestamps: np.ndarray,
    split: dict[str, np.ndarray],
    sequence_length: int,
) -> TemporalDateDataset:
    return TemporalDateDataset(
        sequence_features,
        master_timestamps,
        split,
        sequence_length=sequence_length,
    )


def _causal_sp500_momentum_state(frame: pd.DataFrame) -> np.ndarray:
    """Return the pre-existing F2 20-day S&P state, without future information."""
    close = frame["macro_^GSPC_close"].to_numpy(dtype=np.float64)
    momentum = np.full(len(close), np.nan, dtype=np.float64)
    momentum[20:] = close[20:] / close[:-20] - 1.0
    state = _rolling_zscore_1d(momentum, window=252)
    return (np.clip(state, -3.0, 3.0) / 3.0).astype(np.float32)


def _aligned_market_states(
    master_state: np.ndarray,
    master_timestamps: np.ndarray,
    split: dict[str, np.ndarray],
) -> np.ndarray:
    timestamp_to_index = {str(timestamp): index for index, timestamp in enumerate(master_timestamps)}
    indices = np.asarray(
        [timestamp_to_index[str(timestamp)] for timestamp in split["timestamps"]],
        dtype=np.int64,
    )
    states = master_state[indices, None]
    if not np.isfinite(states).all():
        raise ValueError("S&P market state is non-finite for a scorer split.")
    return states


def _evaluate(
    scores: np.ndarray,
    split: dict[str, np.ndarray],
    cfg: AdvancedScorerConfig,
) -> tuple[dict[str, float], pd.DataFrame]:
    return evaluate_scores(
        scores,
        split["y_return"],
        split["timestamps"],
        horizon=int(np.asarray(split["horizon"]).item()),
        topk=cfg.topk,
        one_way_cost_bps=cfg.one_way_cost_bps,
    )


def _plot(
    metrics: pd.DataFrame,
    daily_by_model: dict[str, pd.DataFrame],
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
    axes[0].legend(ncol=2, fontsize=8)
    axes[0].grid(alpha=0.25)

    x = np.arange(len(metrics))
    width = 0.38
    axes[1].bar(x - width / 2, metrics["rank_ic_mean"], width, label="RankIC")
    axes[1].bar(
        x + width / 2,
        metrics["after_cost_top_bottom_spread_mean"],
        width,
        label="After-cost spread",
    )
    axes[1].set_xticks(x, metrics["model"], rotation=22, ha="right")
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    figure.savefig(out_dir / "advanced_scorer_comparison.png", dpi=170)
    plt.close(figure)


def run_advanced_ablation(
    source_dir: Path,
    f2_data_dir: Path,
    f3_data_dir: Path,
    out_dir: Path,
    cfg: AdvancedScorerConfig,
    model_names: tuple[str, ...] = (
        "topk_tcn_f2",
        "residual_tcn_f3",
        "attention_residual_tcn_f3",
    ),
) -> dict[str, Any]:
    master = pd.read_csv(source_dir / "all_data.csv")
    sequence_features, master_timestamps = build_temporal_sequence_features(master)
    sp500_momentum_state = _causal_sp500_momentum_state(master)
    f2_train = load_scorer_split(f2_data_dir / "train.npz")
    f2_valid = load_scorer_split(f2_data_dir / "valid.npz")
    f3_model_names = {"residual_tcn_f3", "attention_residual_tcn_f3"}
    needs_f3 = bool(set(model_names) & f3_model_names)
    f3_train: dict[str, np.ndarray] | None = None
    f3_valid: dict[str, np.ndarray] | None = None
    if needs_f3:
        f3_train = load_scorer_split(f3_data_dir / "train.npz")
        f3_valid = load_scorer_split(f3_data_dir / "valid.npz")
        if not np.array_equal(f2_train["timestamps"], f3_train["timestamps"]):
            raise ValueError("F2 and F3 train timestamps must align.")
        if not np.array_equal(f2_valid["timestamps"], f3_valid["timestamps"]):
            raise ValueError("F2 and F3 validation timestamps must align.")
    out_dir.mkdir(parents=True, exist_ok=True)

    ridge_f2, ridge_f2_valid_scores = train_ridge(
        f2_train,
        f2_valid,
        alpha=cfg.ridge_alpha,
        target_key="y_rank",
    )
    ridge_f2_train_scores = ridge_f2.predict(
        f2_train["X"].reshape(-1, f2_train["X"].shape[-1])
    ).reshape(f2_train["y_rank"].shape).astype(np.float32)
    ridge_f2_metrics, _ = _evaluate(ridge_f2_valid_scores, f2_valid, cfg)
    ridge_f3 = None
    ridge_f3_valid_scores = None
    ridge_f3_train_scores = None
    if needs_f3:
        assert f3_train is not None and f3_valid is not None
        ridge_f3, ridge_f3_valid_scores = train_ridge(
            f3_train,
            f3_valid,
            alpha=cfg.ridge_alpha,
            target_key="y_rank",
        )
        ridge_f3_train_scores = ridge_f3.predict(
            f3_train["X"].reshape(-1, f3_train["X"].shape[-1])
        ).reshape(f3_train["y_rank"].shape).astype(np.float32)

    f2_train_temporal = _aligned_temporal_dataset(
        sequence_features,
        master_timestamps,
        f2_train,
        cfg.sequence_length,
    )
    f2_valid_temporal = _aligned_temporal_dataset(
        sequence_features,
        master_timestamps,
        f2_valid,
        cfg.sequence_length,
    )
    f2_train_market_states = _aligned_market_states(
        sp500_momentum_state, master_timestamps, f2_train
    )
    f2_valid_market_states = _aligned_market_states(
        sp500_momentum_state, master_timestamps, f2_valid
    )
    f3_train_temporal = None
    f3_valid_temporal = None
    if needs_f3:
        assert f3_train is not None and f3_valid is not None
        f3_train_temporal = _aligned_temporal_dataset(
            sequence_features,
            master_timestamps,
            f3_train,
            cfg.sequence_length,
        )
        f3_valid_temporal = _aligned_temporal_dataset(
            sequence_features,
            master_timestamps,
            f3_valid,
            cfg.sequence_length,
        )

    available_experiment_specs = {
        "topk_tcn_f2": {
            "train": AnchoredDateDataset(
                f2_train_temporal,
                np.zeros_like(f2_train["y_rank"], dtype=np.float32),
                f2_train["y_return"],
            ),
            "valid": AnchoredDateDataset(
                f2_valid_temporal,
                np.zeros_like(f2_valid["y_rank"], dtype=np.float32),
                f2_valid["y_return"],
            ),
            "validation_split": f2_valid,
            "attention": False,
            "anchored": False,
            "portfolio_objective": False,
            "encoder_type": "small_tcn",
            "market_gate": False,
            "feature_names": f2_train["feature_names"].tolist(),
        },
        "portfolio_tcn_f2": {
            "train": AnchoredDateDataset(
                f2_train_temporal,
                np.zeros_like(f2_train["y_rank"], dtype=np.float32),
                f2_train["y_return"],
            ),
            "valid": AnchoredDateDataset(
                f2_valid_temporal,
                np.zeros_like(f2_valid["y_rank"], dtype=np.float32),
                f2_valid["y_return"],
            ),
            "validation_split": f2_valid,
            "attention": False,
            "anchored": False,
            "portfolio_objective": True,
            "encoder_type": "small_tcn",
            "market_gate": False,
            "feature_names": f2_train["feature_names"].tolist(),
        },
        "modern_tcn_f2": {
            "train": AnchoredDateDataset(
                f2_train_temporal, np.zeros_like(f2_train["y_rank"], dtype=np.float32), f2_train["y_return"]
            ),
            "valid": AnchoredDateDataset(
                f2_valid_temporal, np.zeros_like(f2_valid["y_rank"], dtype=np.float32), f2_valid["y_return"]
            ),
            "validation_split": f2_valid,
            "attention": False,
            "anchored": False,
            "portfolio_objective": True,
            "encoder_type": "modern_tcn",
            "market_gate": False,
            "feature_names": f2_train["feature_names"].tolist(),
        },
        "ridge_residual_modern_tcn_f2": {
            "train": AnchoredDateDataset(f2_train_temporal, ridge_f2_train_scores, f2_train["y_return"]),
            "valid": AnchoredDateDataset(f2_valid_temporal, ridge_f2_valid_scores, f2_valid["y_return"]),
            "validation_split": f2_valid,
            "attention": False,
            "anchored": True,
            "portfolio_objective": True,
            "encoder_type": "modern_tcn",
            "market_gate": False,
            "feature_names": f2_train["feature_names"].tolist(),
        },
        "gated_ridge_residual_modern_tcn_f2": {
            "train": AnchoredDateDataset(
                f2_train_temporal, ridge_f2_train_scores, f2_train["y_return"], f2_train_market_states
            ),
            "valid": AnchoredDateDataset(
                f2_valid_temporal, ridge_f2_valid_scores, f2_valid["y_return"], f2_valid_market_states
            ),
            "validation_split": f2_valid,
            "attention": False,
            "anchored": True,
            "portfolio_objective": True,
            "encoder_type": "modern_tcn",
            "market_gate": True,
            "feature_names": f2_train["feature_names"].tolist(),
        },
    }
    if needs_f3:
        assert (
            f3_train is not None
            and f3_valid is not None
            and f3_train_temporal is not None
            and f3_valid_temporal is not None
            and ridge_f3_train_scores is not None
            and ridge_f3_valid_scores is not None
        )
        available_experiment_specs["residual_tcn_f3"] = {
            "train": AnchoredDateDataset(
                f3_train_temporal,
                ridge_f3_train_scores,
                f3_train["y_return"],
            ),
            "valid": AnchoredDateDataset(
                f3_valid_temporal,
                ridge_f3_valid_scores,
                f3_valid["y_return"],
            ),
            "validation_split": f3_valid,
            "attention": False,
            "anchored": True,
            "portfolio_objective": False,
            "encoder_type": "small_tcn",
            "market_gate": False,
            "feature_names": f3_train["feature_names"].tolist(),
        }
        available_experiment_specs["attention_residual_tcn_f3"] = {
            "train": AnchoredDateDataset(
                f3_train_temporal,
                ridge_f3_train_scores,
                f3_train["y_return"],
            ),
            "valid": AnchoredDateDataset(
                f3_valid_temporal,
                ridge_f3_valid_scores,
                f3_valid["y_return"],
            ),
            "validation_split": f3_valid,
            "attention": True,
            "anchored": True,
            "portfolio_objective": False,
            "encoder_type": "small_tcn",
            "market_gate": False,
            "feature_names": f3_train["feature_names"].tolist(),
        }
    unknown_models = sorted(set(model_names) - set(available_experiment_specs))
    if unknown_models:
        raise ValueError(f"Unknown advanced scorer models: {unknown_models}")
    if not model_names:
        raise ValueError("At least one advanced scorer model must be selected.")
    experiment_specs = {
        model_name: available_experiment_specs[model_name]
        for model_name in model_names
    }
    scores_by_model = {
        "ridge_f2": ridge_f2_valid_scores,
    }
    if needs_f3:
        assert ridge_f3_valid_scores is not None
        scores_by_model["ridge_f3"] = ridge_f3_valid_scores
    models: dict[str, AdvancedStockScorer] = {}
    histories: dict[str, list[dict[str, float]]] = {}
    validation_split_by_model = {"ridge_f2": f2_valid}
    if needs_f3:
        assert f3_valid is not None
        validation_split_by_model["ridge_f3"] = f3_valid
    for model_name, spec in experiment_specs.items():
        model, scores, history = train_advanced_model(
            spec["train"],
            spec["valid"],
            spec["validation_split"],
            use_attention=spec["attention"],
            anchored=spec["anchored"],
            use_portfolio_objective=spec["portfolio_objective"],
            encoder_type=spec["encoder_type"],
            use_market_gate=spec["market_gate"],
            ridge_metrics=ridge_f2_metrics,
            monitor_path=out_dir / f"{model_name}_training_history_live.csv",
            cfg=cfg,
            model_name=model_name,
        )
        models[model_name] = model
        scores_by_model[model_name] = scores
        histories[model_name] = history
        validation_split_by_model[model_name] = spec["validation_split"]

    metrics_by_model: dict[str, dict[str, float]] = {}
    daily_by_model: dict[str, pd.DataFrame] = {}
    for model_name, scores in scores_by_model.items():
        metrics, daily = _evaluate(
            scores,
            validation_split_by_model[model_name],
            cfg,
        )
        metrics_by_model[model_name] = metrics
        daily_by_model[model_name] = daily

    joblib.dump(ridge_f2, out_dir / "ridge_f2.joblib")
    if needs_f3:
        assert ridge_f3 is not None
        joblib.dump(ridge_f3, out_dir / "ridge_f3.joblib")
    for model_name, model in models.items():
        torch.save(
            {
                "model_state": model.state_dict(),
                "model_name": model_name,
                "config": asdict(cfg),
                "static_feature_names": experiment_specs[model_name][
                    "feature_names"
                ],
                "encoder_type": experiment_specs[model_name]["encoder_type"],
                "use_market_gate": experiment_specs[model_name]["market_gate"],
            },
            out_dir / f"{model_name}.pt",
        )
    for model_name, daily in daily_by_model.items():
        daily.to_csv(out_dir / f"{model_name}_validation_daily.csv", index=False)
        _monthly_rank_ic(daily).to_csv(
            out_dir / f"{model_name}_validation_monthly.csv",
            index=False,
        )
    for model_name, history in histories.items():
        pd.DataFrame(history).to_csv(
            out_dir / f"{model_name}_training_history.csv",
            index=False,
        )

    metrics_frame = pd.DataFrame(
        [{"model": name, **metrics} for name, metrics in metrics_by_model.items()]
    ).sort_values("rank_ic_mean", ascending=False)
    metrics_frame.to_csv(out_dir / "advanced_scorer_summary.csv", index=False)
    _plot(metrics_frame, daily_by_model, out_dir)
    summary = {
        "validation_period": "2024",
        "test_evaluated": False,
        "trained_models": list(model_names),
        "config": asdict(cfg),
        "models": metrics_by_model,
        "ridge_monitor_stops": {
            name: bool(history and history[-1]["stopped_by_ridge_monitor"])
            for name, history in histories.items()
        },
    }
    (out_dir / "advanced_scorer_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the advanced scorer ablation.")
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
    parser.add_argument(
        "--f3-data-dir",
        type=Path,
        default=Path("data/scorer_f3"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/scorer_advanced_ablation"),
    )
    parser.add_argument("--seed", type=int, default=AdvancedScorerConfig.seed)
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=AdvancedScorerConfig.max_epochs,
    )
    parser.add_argument("--patience", type=int, default=AdvancedScorerConfig.patience)
    parser.add_argument(
        "--monitor-patience",
        type=int,
        default=AdvancedScorerConfig.monitor_patience,
        help="Stop after this many consecutive declining epochs below Ridge on both monitored metrics.",
    )
    parser.add_argument("--device", default=AdvancedScorerConfig.device)
    parser.add_argument(
        "--models",
        default=(
            "topk_tcn_f2,portfolio_tcn_f2,"
            "residual_tcn_f3,attention_residual_tcn_f3"
        ),
        help=(
            "Comma-separated subset of topk_tcn_f2, portfolio_tcn_f2, modern_tcn_f2, "
            "ridge_residual_modern_tcn_f2, gated_ridge_residual_modern_tcn_f2, "
            "residual_tcn_f3, and attention_residual_tcn_f3."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = AdvancedScorerConfig(
        seed=args.seed,
        max_epochs=args.max_epochs,
        patience=args.patience,
        monitor_patience=args.monitor_patience,
        device=args.device,
    )
    summary = run_advanced_ablation(
        args.source_dir,
        args.f2_data_dir,
        args.f3_data_dir,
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
