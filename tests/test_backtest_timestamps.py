from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PACKAGE_PARENT = Path(__file__).resolve().parents[2]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from fppo.baselines import _run_rebalanced_baseline_backtest
from fppo.config import Config


def test_backtest_separates_decision_and_wealth_realization_dates(
    tmp_path: Path,
) -> None:
    prices = np.asarray([[1.0], [1.0], [1.1], [1.2]], dtype=np.float32)
    returns = np.asarray([[0.0], [0.0], [0.1], [1.2 / 1.1 - 1.0]], dtype=np.float32)
    volumes = np.full_like(prices, 1_000_000.0)
    timestamps = pd.Series(
        ["2023-12-29", "2024-01-02", "2024-01-03", "2024-01-04"]
    )

    _run_rebalanced_baseline_backtest(
        Config(impact_k=0.0, adv_participation_limit=0.0),
        prices,
        returns,
        volumes,
        timestamps,
        win_len=1,
        out_dir=tmp_path,
        device=torch.device("cpu"),
        strategy_name="equal_weight",
        weight_fn=lambda _t: np.asarray([1.0]),
    )

    evaluation = pd.read_csv(tmp_path / "eval.csv")
    assert evaluation["decision_timestamp"].tolist() == [
        "2024-01-02",
        "2024-01-03",
    ]
    assert evaluation["timestamp"].tolist() == [
        "2024-01-03",
        "2024-01-04",
    ]
