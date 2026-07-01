from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def wealth_to_returns(frame: pd.DataFrame) -> np.ndarray:
    wealth = frame["wealth"].astype(float).to_numpy()
    if wealth.size == 0:
        raise ValueError("Evaluation frame must contain at least one wealth row.")
    wealth_with_initial = np.concatenate([[1.0], wealth])
    return wealth_with_initial[1:] / wealth_with_initial[:-1] - 1.0


def circular_block_bootstrap(
    agent_returns: np.ndarray,
    baseline_returns: np.ndarray,
    *,
    block_length: int = 10,
    bootstrap_samples: int = 20_000,
    seed: int = 42,
) -> dict[str, object]:
    if agent_returns.shape != baseline_returns.shape:
        raise ValueError("Agent and baseline return series must have equal shape.")
    if agent_returns.ndim != 1 or agent_returns.size == 0:
        raise ValueError("Return series must be non-empty one-dimensional arrays.")
    if block_length <= 0 or bootstrap_samples <= 0:
        raise ValueError("block_length and bootstrap_samples must be positive.")

    sample_size = agent_returns.size
    rng = np.random.default_rng(seed)
    mean_differences = np.empty(bootstrap_samples, dtype=np.float64)
    terminal_wealth_differences = np.empty(
        bootstrap_samples,
        dtype=np.float64,
    )
    offsets = np.arange(block_length)
    for sample_index in range(bootstrap_samples):
        indices: list[int] = []
        while len(indices) < sample_size:
            start = int(rng.integers(sample_size))
            indices.extend(((start + offsets) % sample_size).tolist())
        sampled = np.asarray(indices[:sample_size], dtype=np.int64)
        agent_sample = agent_returns[sampled]
        baseline_sample = baseline_returns[sampled]
        mean_differences[sample_index] = np.mean(
            agent_sample - baseline_sample
        )
        terminal_wealth_differences[sample_index] = (
            np.prod(1.0 + agent_sample) - np.prod(1.0 + baseline_sample)
        )

    quantiles = [0.025, 0.5, 0.975]
    return {
        "block_length": int(block_length),
        "bootstrap_samples": int(bootstrap_samples),
        "seed": int(seed),
        "observed_mean_daily_return_difference": float(
            np.mean(agent_returns - baseline_returns)
        ),
        "mean_daily_return_difference_quantiles": np.quantile(
            mean_differences,
            quantiles,
        ).tolist(),
        "observed_terminal_wealth_difference": float(
            np.prod(1.0 + agent_returns)
            - np.prod(1.0 + baseline_returns)
        ),
        "terminal_wealth_difference_quantiles": np.quantile(
            terminal_wealth_differences,
            quantiles,
        ).tolist(),
        "probability_terminal_wealth_difference_nonpositive": float(
            np.mean(terminal_wealth_differences <= 0.0)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paired circular-block bootstrap for two backtest paths."
    )
    parser.add_argument("--agent-eval", type=Path, required=True)
    parser.add_argument("--baseline-eval", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--block-length", type=int, default=10)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    agent_returns = wealth_to_returns(pd.read_csv(args.agent_eval))
    baseline_returns = wealth_to_returns(pd.read_csv(args.baseline_eval))
    result = {
        "label": args.label,
        "agent_eval": str(args.agent_eval),
        "baseline_eval": str(args.baseline_eval),
        **circular_block_bootstrap(
            agent_returns,
            baseline_returns,
            block_length=args.block_length,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
