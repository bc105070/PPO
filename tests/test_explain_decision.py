from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PACKAGE_PARENT = Path(__file__).resolve().parents[2]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from fppo.explain_decision import explain_decision


def test_explain_decision_reports_timing_weights_and_outcome_boundary(
    tmp_path: Path,
) -> None:
    pd.DataFrame(
        {
            "decision_timestamp": ["2025-01-02"],
            "timestamp": ["2025-01-03"],
            "w0": [0.1],
            "w1": [0.6],
            "w2": [-0.2],
            "gross": [1.01],
            "reward": [0.009],
            "selection_signal_active": [1.0],
            "selection_action_shift_l1": [0.5],
            "selection_action_shift_mean_abs": [0.125],
            "selection_target_weight_shift_l1": [0.2],
            "selection_ic": [0.2],
            "selection_rank_ic": [0.1],
            "turnover": [1.0],
        }
    ).to_csv(tmp_path / "eval.csv", index=False)
    np.save(tmp_path / "eval_selection_scores.npy", np.asarray([[0.7, -0.4]]))

    text = explain_decision(tmp_path, "2025-01-02", top_n=1)

    assert "Decision date: 2025-01-02" in text
    assert "Wealth realization date: 2025-01-03" in text
    assert "asset_0: 0.6000" in text
    assert "asset_1: -0.2000" in text
    assert "Target-weight L1 shift" in text
    assert "not available to the policy" in text


def test_explain_decision_does_not_rank_inactive_scorer(
    tmp_path: Path,
) -> None:
    pd.DataFrame(
        {
            "decision_timestamp": ["2025-01-02"],
            "timestamp": ["2025-01-03"],
            "w0": [1.0],
            "w1": [0.0],
            "w2": [0.0],
            "selection_signal_active": [0.0],
        }
    ).to_csv(tmp_path / "eval.csv", index=False)
    np.save(tmp_path / "eval_selection_scores.npy", np.asarray([[0.0, 0.0]]))

    text = explain_decision(tmp_path, "2025-01-02", top_n=1)

    assert "not applicable" in text
    assert "Top 1 scorer values" not in text
