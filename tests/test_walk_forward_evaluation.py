from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PACKAGE_PARENT = Path(__file__).resolve().parents[2]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from fppo.walk_forward_evaluation import build_fold_frames


def test_fold_frames_keep_validation_labels_out_of_test_year() -> None:
    timestamps = pd.bdate_range("2015-01-02", "2021-12-31")
    frame = pd.DataFrame({"timestamp": timestamps, "asset_0_close": 1.0})
    frames = build_fold_frames(frame, 2021, label_horizon=5)

    assert frames["policy_train"]["timestamp"].iloc[-1].startswith("2020")
    assert frames["scorer_train"]["timestamp"].iloc[-1] < "2019-12-31"
    assert frames["scorer_valid"]["timestamp"].iloc[-1] < "2020-12-31"
    assert frames["scorer_test"]["timestamp"].iloc[0].startswith("2021")
    assert len(frames["scorer_valid"]) + 5 == len(
        frame.loc[frame["timestamp"].dt.year == 2020]
    )
    assert len(frames["scorer_train"]) + 5 == len(
        frame.loc[frame["timestamp"].dt.year <= 2019]
    )


def test_fold_frames_reject_nonpositive_label_horizon() -> None:
    timestamps = pd.bdate_range("2015-01-02", "2021-12-31")
    frame = pd.DataFrame({"timestamp": timestamps, "asset_0_close": 1.0})
    try:
        build_fold_frames(frame, 2021, label_horizon=0)
    except ValueError as exc:
        assert "label_horizon" in str(exc)
    else:
        raise AssertionError("Expected a validation error for a zero label horizon.")
