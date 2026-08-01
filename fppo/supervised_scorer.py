from __future__ import annotations

"""Train and evaluate temporal-split supervised cross-sectional stock scorers."""

import argparse
import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .prepare_scorer_data import cross_sectional_rank


@dataclass(frozen=True)
class ScorerConfig:
    """Hyperparameters shared by ridge and MLP scorer training/evaluation."""
    seed: int = 42
    ridge_alpha: float = 10.0
    hidden_1: int = 32
    hidden_2: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 4096
    max_epochs: int = 100
    patience: int = 10
    topk: int = 5
    one_way_cost_bps: float = 10.0
    device: str = "cpu"


class SupervisedStockScorer(nn.Module):
    """Compact per-asset MLP that maps engineered features to one score."""
    def __init__(self, feature_dim: int, hidden_1: int = 32, hidden_2: int = 16):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(feature_dim, hidden_1),
            nn.ReLU(),
            nn.Linear(hidden_1, hidden_2),
            nn.ReLU(),
            nn.Linear(hidden_2, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


def set_seed(seed: int) -> None:
    """Seed all stochastic training sources used by this module."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_scorer_split(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key].copy() for key in data.files}


def _row_correlation(lhs: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    lhs_centered = lhs - lhs.mean(axis=1, keepdims=True)
    rhs_centered = rhs - rhs.mean(axis=1, keepdims=True)
    numerator = np.sum(lhs_centered * rhs_centered, axis=1)
    denominator = np.sqrt(
        np.sum(lhs_centered * lhs_centered, axis=1)
        * np.sum(rhs_centered * rhs_centered, axis=1)
    )
    return np.divide(
        numerator,
        denominator,
        out=np.full(lhs.shape[0], np.nan, dtype=np.float64),
        where=denominator > 1e-12,
    )


def _score_weights(scores: np.ndarray, topk: int) -> np.ndarray:
    dates, assets = scores.shape
    k = max(1, min(int(topk), assets // 2))
    weights = np.zeros((dates, assets), dtype=np.float64)
    order = np.argsort(scores, axis=1)
    rows = np.arange(dates)[:, None]
    weights[rows, order[:, -k:]] = 1.0 / k
    weights[rows, order[:, :k]] = -1.0 / k
    return weights


def evaluate_scores(
    scores: np.ndarray,
    forward_returns: np.ndarray,
    timestamps: np.ndarray,
    horizon: int,
    topk: int = 5,
    one_way_cost_bps: float = 10.0,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Measure IC and an execution-cost-adjusted top-minus-bottom proxy spread."""
    if scores.shape != forward_returns.shape:
        raise ValueError("scores and forward_returns must have identical [date, asset] shapes.")
    if scores.ndim != 2 or len(timestamps) != scores.shape[0]:
        raise ValueError("Expected scores [date, asset] aligned with timestamps.")
    if not np.isfinite(scores).all() or not np.isfinite(forward_returns).all():
        raise ValueError("Evaluation inputs must be finite.")

    score_rank = cross_sectional_rank(scores).astype(np.float64)
    return_rank = cross_sectional_rank(forward_returns).astype(np.float64)
    pearson_ic = _row_correlation(scores.astype(np.float64), forward_returns.astype(np.float64))
    rank_ic = _row_correlation(score_rank, return_rank)

    # Rebalance only once per label horizon, avoiding overlapping-return accounting.
    rebalance_indices = np.arange(0, scores.shape[0], max(1, int(horizon)))
    rebalance_scores = scores[rebalance_indices]
    rebalance_returns = forward_returns[rebalance_indices]
    weights = _score_weights(rebalance_scores, topk=topk)
    gross_spread = np.sum(weights * rebalance_returns, axis=1)
    previous_weights = np.vstack([np.zeros((1, weights.shape[1])), weights[:-1]])
    one_way_turnover = 0.5 * np.sum(np.abs(weights - previous_weights), axis=1)
    cost_rate = float(one_way_cost_bps) / 10_000.0
    net_spread = gross_spread - cost_rate * one_way_turnover

    rank_ic_std = float(np.nanstd(rank_ic, ddof=0))
    metrics = {
        "pearson_ic_mean": float(np.nanmean(pearson_ic)),
        "pearson_ic_std": float(np.nanstd(pearson_ic, ddof=0)),
        "rank_ic_mean": float(np.nanmean(rank_ic)),
        "rank_ic_std": rank_ic_std,
        "icir": float(np.nanmean(rank_ic) / rank_ic_std) if rank_ic_std > 1e-12 else 0.0,
        "gross_top_bottom_spread_mean": float(np.mean(gross_spread)),
        "after_cost_top_bottom_spread_mean": float(np.mean(net_spread)),
        "top_bottom_positive_fraction": float(np.mean(net_spread > 0.0)),
        "mean_one_way_turnover": float(np.mean(one_way_turnover)),
        "score_rank_turnover": float(np.mean(np.abs(np.diff(score_rank, axis=0)))) if len(scores) > 1 else 0.0,
        "rebalance_count": int(len(rebalance_indices)),
        "topk": int(max(1, min(int(topk), scores.shape[1] // 2))),
        "one_way_cost_bps": float(one_way_cost_bps),
        "horizon": int(horizon),
    }

    daily = pd.DataFrame(
        {
            "timestamp": timestamps.astype(str),
            "pearson_ic": pearson_ic,
            "rank_ic": rank_ic,
        }
    )
    return metrics, daily


def _target_key(target: str) -> str:
    if target == "return":
        return "y_return"
    if target == "rank":
        return "y_rank"
    raise ValueError(f"Unsupported scorer target: {target}")


def _flatten(
    split: dict[str, np.ndarray],
    target_key: str = "y_return",
) -> tuple[np.ndarray, np.ndarray]:
    features = split["X"].reshape(-1, split["X"].shape[-1]).astype(np.float32)
    targets = split[target_key].reshape(-1).astype(np.float32)
    return features, targets


def train_ridge(
    train: dict[str, np.ndarray],
    validation: dict[str, np.ndarray],
    alpha: float,
    target_key: str = "y_return",
) -> tuple[Ridge, np.ndarray]:
    """Fit the deterministic linear benchmark on train rows only."""
    train_x, train_y = _flatten(train, target_key=target_key)
    model = Ridge(alpha=float(alpha), fit_intercept=True)
    model.fit(train_x, train_y)
    validation_scores = model.predict(
        validation["X"].reshape(-1, validation["X"].shape[-1])
    ).reshape(validation[target_key].shape)
    return model, validation_scores.astype(np.float32)


def train_mlp(
    train: dict[str, np.ndarray],
    validation: dict[str, np.ndarray],
    cfg: ScorerConfig,
    target_key: str = "y_return",
) -> tuple[SupervisedStockScorer, np.ndarray, list[dict[str, float]], float]:
    """Fit the MLP on the train split and select it using held-out validation."""
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    train_x, train_y = _flatten(train, target_key=target_key)
    # Normalize targets for stable MLP gradients, then restore the score scale
    # before cross-sectional validation/evaluation.
    target_scale = float(np.std(train_y))
    if target_scale <= 1e-8:
        target_scale = 1.0

    dataset = TensorDataset(
        torch.from_numpy(train_x),
        torch.from_numpy(train_y / target_scale),
    )
    generator = torch.Generator()
    generator.manual_seed(cfg.seed)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    model = SupervisedStockScorer(
        feature_dim=train_x.shape[-1],
        hidden_1=cfg.hidden_1,
        hidden_2=cfg.hidden_2,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    loss_fn = nn.HuberLoss(delta=1.0)

    validation_x = torch.from_numpy(
        validation["X"].reshape(-1, validation["X"].shape[-1]).astype(np.float32)
    ).to(device)
    best_rank_ic = -np.inf
    best_state: dict[str, torch.Tensor] | None = None
    best_scores: np.ndarray | None = None
    stale_epochs = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            prediction = model(batch_x)
            loss = loss_fn(prediction, batch_y)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += float(loss.detach().cpu()) * len(batch_x)
            total_count += len(batch_x)

        model.eval()
        with torch.no_grad():
            validation_scores = (
                model(validation_x).cpu().numpy().reshape(validation[target_key].shape)
                * target_scale
            )
        # Early stopping selects the model by validation RankIC, the intended
        # cross-sectional ordering objective rather than raw regression loss.
        validation_rank = cross_sectional_rank(validation_scores)
        target_rank = validation["y_rank"]
        rank_ic = float(np.nanmean(_row_correlation(validation_rank, target_rank)))
        epoch_record = {
            "epoch": float(epoch),
            "train_huber_loss": total_loss / max(total_count, 1),
            "validation_rank_ic": rank_ic,
        }
        history.append(epoch_record)

        if rank_ic > best_rank_ic + 1e-6:
            best_rank_ic = rank_ic
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_scores = validation_scores.astype(np.float32)
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= cfg.patience:
                break

    if best_state is None or best_scores is None:
        raise RuntimeError("MLP training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    return model, best_scores, history, target_scale


def _monthly_rank_ic(daily: pd.DataFrame) -> pd.DataFrame:
    output = daily.copy()
    output["month"] = pd.to_datetime(output["timestamp"]).dt.to_period("M").astype(str)
    return output.groupby("month", as_index=False).agg(
        mean=("rank_ic", "mean"),
        std=("rank_ic", "std"),
        count=("rank_ic", "count"),
    )


def _plot_validation(
    daily_by_model: dict[str, pd.DataFrame],
    history: list[dict[str, float]],
    out_path: Path,
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(out_path.parent / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    for name, daily in daily_by_model.items():
        rolling = daily["rank_ic"].rolling(20, min_periods=5).mean()
        axes[0].plot(pd.to_datetime(daily["timestamp"]), rolling, label=name)
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_title("Validation 20-day rolling RankIC")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    if history:
        history_frame = pd.DataFrame(history)
        axes[1].plot(history_frame["epoch"], history_frame["validation_rank_ic"])
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_title("MLP validation RankIC by epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.25)
    figure.savefig(out_path, dpi=160)
    plt.close(figure)


def run_scorer_training(
    data_dir: Path,
    out_dir: Path,
    cfg: ScorerConfig,
    ridge_only: bool = False,
    target: str = "return",
) -> dict:
    """Train benchmark/scorer models and persist validation metrics and outputs."""
    train = load_scorer_split(data_dir / "train.npz")
    validation = load_scorer_split(data_dir / "valid.npz")
    horizon = int(np.asarray(train["horizon"]).item())
    feature_spec_path = data_dir / "feature_spec.json"
    stage = (
        json.loads(feature_spec_path.read_text(encoding="utf-8")).get("stage", "unknown")
        if feature_spec_path.exists()
        else "unknown"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    target_key = _target_key(target)
    validation_target = validation[target_key]

    ridge, ridge_scores = train_ridge(
        train,
        validation,
        alpha=cfg.ridge_alpha,
        target_key=target_key,
    )
    ridge_metrics, ridge_daily = evaluate_scores(
        ridge_scores,
        validation["y_return"],
        validation["timestamps"],
        horizon=horizon,
        topk=cfg.topk,
        one_way_cost_bps=cfg.one_way_cost_bps,
    )
    ridge_metrics["validation_target_huber_loss"] = float(
        np.mean(
            np.where(
                np.abs(ridge_scores - validation_target) <= 1.0,
                0.5 * (ridge_scores - validation_target) ** 2,
                np.abs(ridge_scores - validation_target) - 0.5,
            )
        )
    )
    joblib.dump(ridge, out_dir / "ridge.joblib")
    ridge_daily.to_csv(out_dir / "ridge_validation_daily.csv", index=False)
    _monthly_rank_ic(ridge_daily).to_csv(out_dir / "ridge_validation_monthly.csv", index=False)

    summary = {
        "stage": stage,
        "data_dir": str(data_dir),
        "test_evaluated": False,
        "target": target,
        "selection_rule": "Choose using 2024 validation RankIC and after-cost spread only.",
        "config": asdict(cfg),
        "ridge": ridge_metrics,
    }

    if not ridge_only:
        mlp, mlp_scores, history, target_scale = train_mlp(
            train,
            validation,
            cfg,
            target_key=target_key,
        )
        mlp_metrics, mlp_daily = evaluate_scores(
            mlp_scores,
            validation["y_return"],
            validation["timestamps"],
            horizon=horizon,
            topk=cfg.topk,
            one_way_cost_bps=cfg.one_way_cost_bps,
        )
        mlp_metrics["validation_target_huber_loss"] = float(
            nn.functional.huber_loss(
                torch.from_numpy(mlp_scores),
                torch.from_numpy(validation_target),
                delta=target_scale,
            ).item()
        )
        torch.save(
            {
                "model_state": mlp.state_dict(),
                "feature_dim": int(train["X"].shape[-1]),
                "feature_names": train["feature_names"].tolist(),
                "target_scale": target_scale,
                "target": target,
                "config": asdict(cfg),
            },
            out_dir / "mlp.pt",
        )
        mlp_daily.to_csv(out_dir / "mlp_validation_daily.csv", index=False)
        _monthly_rank_ic(mlp_daily).to_csv(out_dir / "mlp_validation_monthly.csv", index=False)
        pd.DataFrame(history).to_csv(out_dir / "mlp_training_history.csv", index=False)
        _plot_validation(
            {"Ridge": ridge_daily, "MLP": mlp_daily},
            history,
            out_dir / "validation_rank_ic.png",
        )
        summary["mlp"] = mlp_metrics

    (out_dir / "validation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def run_f0_training(
    data_dir: Path,
    out_dir: Path,
    cfg: ScorerConfig,
) -> dict:
    return run_scorer_training(
        data_dir,
        out_dir,
        cfg,
        ridge_only=False,
        target="rank",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train supervised stock scorers.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/scorer_f0"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/scorer_f0"))
    parser.add_argument("--seed", type=int, default=ScorerConfig.seed)
    parser.add_argument("--ridge-alpha", type=float, default=ScorerConfig.ridge_alpha)
    parser.add_argument("--max-epochs", type=int, default=ScorerConfig.max_epochs)
    parser.add_argument("--patience", type=int, default=ScorerConfig.patience)
    parser.add_argument("--batch-size", type=int, default=ScorerConfig.batch_size)
    parser.add_argument("--topk", type=int, default=ScorerConfig.topk)
    parser.add_argument("--one-way-cost-bps", type=float, default=ScorerConfig.one_way_cost_bps)
    parser.add_argument("--device", default=ScorerConfig.device)
    parser.add_argument(
        "--target",
        choices=["return", "rank"],
        default="rank",
        help="Supervised target used to train the scorer.",
    )
    parser.add_argument(
        "--ridge-only",
        action="store_true",
        help="Train only Ridge for controlled feature-block experiments.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ScorerConfig(
        seed=args.seed,
        ridge_alpha=args.ridge_alpha,
        max_epochs=args.max_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        topk=args.topk,
        one_way_cost_bps=args.one_way_cost_bps,
        device=args.device,
    )
    summary = run_scorer_training(
        args.data_dir,
        args.out_dir,
        cfg,
        ridge_only=args.ridge_only,
        target=args.target,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
