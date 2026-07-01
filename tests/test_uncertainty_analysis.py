from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PACKAGE_PARENT = Path(__file__).resolve().parents[2]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from fppo.uncertainty_analysis import (
    circular_block_bootstrap,
    wealth_to_returns,
)


def test_wealth_to_returns_includes_initial_wealth() -> None:
    returns = wealth_to_returns(pd.DataFrame({"wealth": [1.1, 1.21]}))
    assert np.allclose(returns, [0.1, 0.1])


def test_block_bootstrap_is_deterministic_and_detects_identical_paths() -> None:
    returns = np.asarray([0.01, -0.02, 0.03, 0.0])
    first = circular_block_bootstrap(
        returns,
        returns,
        block_length=2,
        bootstrap_samples=100,
        seed=7,
    )
    second = circular_block_bootstrap(
        returns,
        returns,
        block_length=2,
        bootstrap_samples=100,
        seed=7,
    )

    assert first == second
    assert first["observed_terminal_wealth_difference"] == 0.0
    assert first["terminal_wealth_difference_quantiles"] == [0.0, 0.0, 0.0]
