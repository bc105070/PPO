from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PACKAGE_PARENT = Path(__file__).resolve().parents[2]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from fppo.data import load_aligned_selection_scores
from fppo.timesfm_selection_scorer import TimesFMScorerConfig, build_timesfm_score_bundle


def _write_market_fixture(source_dir: Path, rows: int = 12, assets: int = 4) -> None:
    source_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2024-01-02", periods=rows, freq="B")
    frame = pd.DataFrame({"timestamp": dates.strftime("%Y-%m-%d")})
    for asset in range(assets):
        close = 100.0 + asset + np.arange(rows, dtype=np.float64) * (1.0 + 0.1 * asset)
        frame[f"asset_{asset}_close"] = close
        frame[f"asset_{asset}_high"] = close * 1.01
        frame[f"asset_{asset}_low"] = close * 0.99
        frame[f"asset_{asset}_volume"] = 1_000_000 + 1000 * asset
    frame.to_csv(source_dir / "all_data.csv", index=False)
    frame.to_csv(source_dir / "train.csv", index=False)


def test_timesfm_dry_run_writes_isolated_bundle(tmp_path: Path) -> None:
    source_dir = tmp_path / "market"
    out_path = tmp_path / "timesfm_selection_scores.npz"
    old_bundle_path = tmp_path / "ppo_selection_scores.npz"
    old_bundle_path.write_bytes(b"existing-bundle")
    _write_market_fixture(source_dir)

    summary = build_timesfm_score_bundle(
        source_dir,
        out_path,
        TimesFMScorerConfig(
            context_len=4,
            max_dates=2,
            asset_limit=3,
            batch_size=2,
            dry_run=True,
        ),
    )

    assert out_path.exists()
    assert old_bundle_path.read_bytes() == b"existing-bundle"
    assert summary["computed_dates"] == 2
    assert summary["computed_asset_predictions"] == 6
    assert summary["hidden_representation_available"] is False

    with np.load(out_path) as bundle:
        assert bundle["timestamps"].shape == (12,)
        assert bundle["timesfm_composite"].shape == (12, 4)
        assert bundle["timesfm_forecast_rank"].shape == (12, 4)
        assert bundle["timesfm_uncertainty_rank"].shape == (12, 4)
        assert bundle["timesfm_available"].sum() == 6
        assert np.array_equal(bundle["ppo_asset_indices"], np.arange(4))


def test_timesfm_bundle_can_feed_ppo_loader(tmp_path: Path) -> None:
    source_dir = tmp_path / "market"
    out_path = tmp_path / "timesfm_selection_scores.npz"
    _write_market_fixture(source_dir)
    build_timesfm_score_bundle(
        source_dir,
        out_path,
        TimesFMScorerConfig(context_len=4, max_dates=2, dry_run=True),
    )

    aligned = load_aligned_selection_scores(
        source_dir / "train.csv",
        out_path,
        "timesfm_composite",
        asset_count=4,
        lag=1,
    )

    assert aligned.shape == (12, 4)
    assert np.isfinite(aligned).all()
