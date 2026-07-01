from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PACKAGE_PARENT = Path(__file__).resolve().parents[2]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from fppo.tree_scorer_ablation import rank_blend, ranker_labels


def test_ranker_labels_preserve_cross_sectional_order() -> None:
    ranks = np.array(
        [
            [-1.0, -0.5, 0.0, 0.5, 1.0],
            [1.0, 0.5, 0.0, -0.5, -1.0],
        ],
        dtype=np.float32,
    )

    labels = ranker_labels(ranks)

    assert labels.dtype == np.int32
    np.testing.assert_array_equal(labels[0], [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(labels[1], [4, 3, 2, 1, 0])


def test_rank_blend_uses_comparable_cross_sectional_ranks() -> None:
    ridge = np.array([[100.0, 200.0, 300.0]], dtype=np.float32)
    tree = np.array([[3.0, 2.0, 1.0]], dtype=np.float32)

    blended = rank_blend(ridge, tree, ridge_weight=0.75)

    np.testing.assert_allclose(blended, [[-0.5, 0.0, 0.5]])
