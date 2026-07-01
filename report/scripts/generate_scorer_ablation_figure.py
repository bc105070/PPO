import os
import tempfile
from pathlib import Path

cache_root = Path(tempfile.gettempdir()) / "fppo-report-figures"
os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(cache_root / "xdg"))

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = PROJECT_ROOT / "runs" / "scorer_ordered_p1_fixed"
OUTPUT_PATH = PROJECT_ROOT / "report" / "figures" / "scorer_component_ablation.png"

MODELS = [
    ("no_scorer", "No Scorer"),
    ("ridge_only", "Ridge"),
    ("frozen_blend", "Frozen Blend"),
    ("trainable_hybrid", "Trainable Hybrid"),
]

COLORS = {
    "no_scorer": "#6B7280",
    "ridge_only": "#D97706",
    "frozen_blend": "#0F766E",
    "trainable_hybrid": "#2563EB",
}


def column_score(values: np.ndarray, higher_is_better: bool) -> np.ndarray:
    low = float(values.min())
    high = float(values.max())
    if np.isclose(low, high):
        return np.full_like(values, 0.5, dtype=float)
    score = (values - low) / (high - low)
    return score if higher_is_better else 1.0 - score


def main() -> None:
    rows = []
    wealth_frames = {}
    for model_key, label in MODELS:
        evaluation = pd.read_csv(RUN_ROOT / model_key / "eval.csv")
        metrics = pd.read_json(
            RUN_ROOT / model_key / "eval_plots" / "eval_metrics.json",
            typ="series",
        )
        evaluation["timestamp"] = pd.to_datetime(evaluation["timestamp"])
        wealth_frames[model_key] = evaluation
        rows.append(
            {
                "model": label,
                "total_return": float(metrics["total_return"]),
                "sharpe": float(metrics["sharpe"]),
                "max_drawdown": abs(float(metrics["max_drawdown"])),
                "turnover": float(evaluation["turnover"].mean()),
            }
        )

    summary = pd.DataFrame(rows)
    raw_values = summary[
        ["total_return", "sharpe", "max_drawdown", "turnover"]
    ].to_numpy()
    benefit_scores = np.column_stack(
        [
            column_score(raw_values[:, 0], True),
            column_score(raw_values[:, 1], True),
            column_score(raw_values[:, 2], False),
            column_score(raw_values[:, 3], False),
        ]
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
        }
    )
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(13.2, 4.8),
        gridspec_kw={"width_ratios": [1.35, 1.0]},
    )

    wealth_ax = axes[0]
    for model_key, label in MODELS:
        evaluation = wealth_frames[model_key]
        wealth_ax.plot(
            evaluation["timestamp"],
            evaluation["wealth"],
            color=COLORS[model_key],
            linewidth=2.5 if model_key == "trainable_hybrid" else 1.7,
            label=label,
        )
    wealth_ax.axhline(1.0, color="#9CA3AF", linewidth=0.9, linestyle="--")
    wealth_ax.set_title("(a) Development-period wealth")
    wealth_ax.set_xlabel("Date")
    wealth_ax.set_ylabel("Portfolio wealth")
    wealth_ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    wealth_ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    wealth_ax.grid(alpha=0.22)
    wealth_ax.legend(frameon=False, ncol=2, loc="upper left")

    matrix_ax = axes[1]
    image = matrix_ax.imshow(
        benefit_scores,
        cmap="YlGn",
        vmin=0.0,
        vmax=1.0,
        aspect="auto",
    )
    matrix_ax.set_title("(b) Component-level risk-return comparison")
    matrix_ax.set_xticks(range(4))
    matrix_ax.set_xticklabels(
        ["Return", "Sharpe", "|Max DD|", "L1 Turnover"],
        rotation=25,
        ha="right",
    )
    matrix_ax.set_yticks(range(len(MODELS)))
    matrix_ax.set_yticklabels(summary["model"])
    matrix_ax.tick_params(length=0)

    annotations = np.column_stack(
        [
            [f"{value:.1%}" for value in summary["total_return"]],
            [f"{value:.2f}" for value in summary["sharpe"]],
            [f"{value:.1%}" for value in summary["max_drawdown"]],
            [f"{value:.3f}" for value in summary["turnover"]],
        ]
    )
    for row_index in range(annotations.shape[0]):
        for column_index in range(annotations.shape[1]):
            text_color = "white" if benefit_scores[row_index, column_index] > 0.68 else "#111827"
            matrix_ax.text(
                column_index,
                row_index,
                annotations[row_index, column_index],
                ha="center",
                va="center",
                color=text_color,
                fontweight="semibold",
            )

    colorbar = figure.colorbar(image, ax=matrix_ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Within-column relative performance")
    colorbar.set_ticks([0.0, 0.5, 1.0])
    colorbar.set_ticklabels(["Lower", "Middle", "Higher"])

    figure.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, dpi=220, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
