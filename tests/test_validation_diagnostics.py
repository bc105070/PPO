from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PACKAGE_PARENT = Path(__file__).resolve().parents[2]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from fppo.validation import _wealth_diagnostics


def test_wealth_diagnostics_include_first_return_and_initial_drawdown() -> None:
    returns, drawdown = _wealth_diagnostics(np.asarray([0.9, 0.99, 1.089]))

    assert np.allclose(returns, [-0.1, 0.1, 0.1])
    assert np.allclose(drawdown, [-0.1, -0.01, 0.0])
