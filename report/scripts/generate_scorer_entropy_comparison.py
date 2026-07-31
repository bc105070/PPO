"""Plot full-training PPO action entropy before and after scorer integration."""

import os
import tempfile
from pathlib import Path

cache_root = Path(tempfile.gettempdir()) / "fppo-report-figures"
os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(cache_root / "xdg"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = PROJECT_ROOT / "runs" / "scorer_ordered_p1_fixed"
OUTPUT_PATH = PROJECT_ROOT / "report" / "figures" / "scorer_entropy_training_comparison.png"

RUNS = (
    ("no_scorer", "PPO only (no scorer)", "#4B5563"),
    ("ridge_only", "PPO + Ridge scorer", "#D97706"),
    ("frozen_blend", "PPO + frozen Ridge/TCN blend", "#0F766E"),
    ("trainable_hybrid", "PPO + trainable hybrid", "#2563EB"),
)


def load_entropy(run_name: str) -> pd.DataFrame:
    path = RUN_ROOT / run_name / "logs.csv"
    frame = pd.read_csv(path, usecols=["iter", "policy_entropy"])
    if frame.empty or frame[["iter", "policy_entropy"]].isna().any().any():
        raise ValueError(f"Missing finite entropy diagnostics in {path}.")
    if frame["iter"].duplicated().any():
        raise ValueError(f"Duplicate training iterations in {path}.")
    return frame.sort_values("iter")


def main() -> None:
    series = [(label, color, load_entropy(run_name)) for run_name, label, color in RUNS]
    reference_iterations = series[0][2]["iter"].to_numpy()
    for label, _, frame in series[1:]:
        if not np.array_equal(frame["iter"].to_numpy(), reference_iterations):
            raise ValueError(f"Training iterations for {label} do not match the PPO-only control.")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
    })
    figure, axes = plt.subplots(1, 2, figsize=(12.8, 4.7), sharex=True)
    entropy_axis, delta_axis = axes
    control_entropy = series[0][2]["policy_entropy"].to_numpy()

    for label, color, frame in series:
        entropy_axis.plot(
            frame["iter"],
            frame["policy_entropy"],
            color=color,
            linewidth=1.7,
            label=label,
        )
        delta_axis.plot(
            frame["iter"],
            frame["policy_entropy"].to_numpy() - control_entropy,
            color=color,
            linewidth=1.7,
            label=label,
        )

    entropy_axis.set_title("(a) Policy entropy over all training iterations")
    entropy_axis.set_ylabel("Joint Gaussian policy entropy")
    entropy_axis.grid(alpha=0.22)
    entropy_axis.legend(frameon=False, loc="upper right", fontsize=8.3)

    delta_axis.axhline(0.0, color="#6B7280", linewidth=1.0, linestyle="--")
    delta_axis.set_title("(b) Entropy change relative to PPO only")
    delta_axis.set_ylabel("Entropy difference from no-scorer control")
    delta_axis.grid(alpha=0.22)

    for axis in axes:
        axis.set_xlabel("PPO training iteration")
        axis.set_xlim(float(reference_iterations.min()), float(reference_iterations.max()))

    figure.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, dpi=220, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
