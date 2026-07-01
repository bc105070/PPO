from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PACKAGE_PARENT = Path(__file__).resolve().parents[2]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from fppo.prepare_scorer_data import validate_forward_label_boundaries


def _frame(dates: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"timestamp": dates})


def test_forward_labels_may_finish_inside_an_embargo_gap() -> None:
    timestamps = np.asarray(
        [
            "2023-12-20",
            "2023-12-21",
            "2023-12-22",
            "2023-12-26",
            "2023-12-27",
            "2023-12-28",
            "2023-12-29",
            "2024-01-02",
            "2024-01-03",
            "2024-01-04",
            "2024-01-05",
            "2024-01-08",
            "2024-01-09",
            "2024-01-10",
            "2024-01-11",
        ]
    )
    metadata = validate_forward_label_boundaries(
        timestamps,
        {
            "train": _frame(["2023-12-20", "2023-12-21"]),
            "valid": _frame(["2024-01-02", "2024-01-03"]),
            "test": _frame(
                [
                    "2024-01-08",
                    "2024-01-09",
                    "2024-01-10",
                    "2024-01-11",
                ]
            ),
        },
        horizon=2,
    )

    assert metadata["train"]["last_label_end_date"] == "2023-12-26"
    assert metadata["train"]["embargo_rows"] == 5


def test_forward_labels_cannot_cross_into_the_next_split() -> None:
    timestamps = np.asarray(
        [
            "2023-12-20",
            "2023-12-21",
            "2023-12-22",
            "2023-12-26",
            "2023-12-27",
            "2023-12-28",
            "2023-12-29",
        ]
    )
    with pytest.raises(ValueError, match="cross into valid"):
        validate_forward_label_boundaries(
            timestamps,
            {
                "train": _frame(["2023-12-20", "2023-12-21"]),
                "valid": _frame(["2023-12-22", "2023-12-26"]),
                "test": _frame(["2023-12-27", "2023-12-28"]),
            },
            horizon=2,
        )
