from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PACKAGE_PARENT = Path(__file__).resolve().parents[2]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from fppo.reporting import compute_eval_metrics


def test_eval_metrics_include_first_realized_return_from_initial_wealth() -> None:
    frame = pd.DataFrame({"wealth": [1.10, 1.21]})

    metrics = compute_eval_metrics(frame, ann=2.0)

    expected_returns = np.asarray([0.10, 0.10])
    assert np.isclose(metrics["total_return"], 0.21)
    assert metrics["n_days"] == 2
    assert np.isclose(metrics["win_rate"], 1.0)
    assert np.isclose(metrics["annual_vol"], expected_returns.std() * np.sqrt(2.0))


def test_eval_metrics_drawdown_is_measured_from_initial_wealth() -> None:
    frame = pd.DataFrame({"wealth": [0.90, 0.95]})

    metrics = compute_eval_metrics(frame)

    assert np.isclose(metrics["total_return"], -0.05)
    assert np.isclose(metrics["max_drawdown"], -0.10)
    assert metrics["max_drawdown_duration_days"] == 2


def test_eval_metrics_do_not_count_wealth_highs_as_drawdown() -> None:
    frame = pd.DataFrame({"wealth": [1.0, 1.1, 1.1, 1.2]})

    metrics = compute_eval_metrics(frame)

    assert metrics["max_drawdown"] == 0.0
    assert metrics["max_drawdown_duration_days"] == 0


def test_sortino_uses_zero_target_downside_deviation() -> None:
    frame = pd.DataFrame({"wealth": [1.10, 1.045, 1.1495]})
    metrics = compute_eval_metrics(frame, ann=3.0)
    returns = np.asarray([0.10, -0.05, 0.10])
    downside_deviation = np.sqrt(np.mean(np.minimum(returns, 0.0) ** 2))
    expected = returns.mean() / downside_deviation * np.sqrt(3.0)

    assert np.isclose(metrics["sortino"], expected)
