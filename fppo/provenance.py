from __future__ import annotations

"""Create reproducibility manifests and content hashes for every experiment."""

import hashlib
import json
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import Config
from .data import market_asset_indices


CORE_SOURCE_FILES = (
    "config.py",
    "data.py",
    "env.py",
    "portfolio.py",
    "reward.py",
    "ppo.py",
    "models.py",
    "runner.py",
    "baselines.py",
    "reporting.py",
    "evaluation_protocol.py",
    "prepare_scorer_data.py",
    "supervised_scorer.py",
    "temporal_scorer.py",
    "advanced_scorer_ablation.py",
    "build_ppo_scorer_scores.py",
    "ablation.py",
    "ppo_tuning_ablation.py",
    "scorer_ppo_ablation.py",
    "final_evaluation.py",
    "uncertainty_analysis.py",
    "provenance.py",
    "explain_decision.py",
)


def sha256_file(path: Path) -> str:
    """Hash a file in chunks so large datasets/checkpoints stay memory-safe."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def source_fingerprint(project_root: Path) -> dict[str, str]:
    """Fingerprint the source files that define an experiment's behavior."""
    return {
        name: sha256_file(project_root / name)
        for name in CORE_SOURCE_FILES
        if (project_root / name).exists()
    }


def experiment_manifest(
    cfg: Config,
    *,
    phase: str,
    market_data_path: Path,
    checkpoint_path: Path | None = None,
    evaluation_data_path: Path | None = None,
    result_path: Path | None = None,
) -> dict[str, Any]:
    """Record configuration, timing rules, asset order, and immutable file hashes."""
    project_root = Path(__file__).resolve().parent
    asset_indices = market_asset_indices(market_data_path)
    ticker_mapping_path = market_data_path.parent / "ticker_mapping.json"
    asset_tickers = None
    if asset_indices is not None and ticker_mapping_path.exists():
        mapping = json.loads(ticker_mapping_path.read_text(encoding="utf-8"))
        assets = mapping.get("assets", {})
        asset_tickers = [
            assets.get(f"asset_{int(index)}", {}).get("ticker")
            for index in asset_indices
        ]
    # Record the information-set contract beside hashes: reproducibility covers
    # both exact bytes and the intended decision/execution chronology.
    manifest: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "command": sys.argv,
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": cfg.device,
        },
        "effective_config": _json_value(asdict(cfg)),
        "market_data": {
            "path": str(market_data_path),
            "sha256": sha256_file(market_data_path),
            "asset_indices_in_model_order": (
                asset_indices.tolist() if asset_indices is not None else None
            ),
            "asset_tickers_in_model_order": asset_tickers,
            "asset_order_rule": (
                "lexicographic CSV column order; scorer bundles must carry "
                "matching ppo_asset_indices metadata"
            ),
        },
        "information_timing": {
            "state_window": "rows [t-win_len, t), ending at t-1",
            "execution_price": "close at decision date t",
            "wealth_realization": "return from t to t+1",
            "external_scorer_lag_trading_days": cfg.selection_score_lag,
        },
        "reward_definition": {
            "wealth_transition": "W[t+1] = W[t] * gross[t+1] - transaction_cost[t]",
            "environment_reward": (
                "log(W[t+1]) - log(W[t]) - cash_penalty "
                "- drawdown_penalty - lambda_turnover * L1_weight_change"
            ),
            "transaction_cost_charged_once": True,
            "turnover_penalty_convention": "L1 weight change",
            "reported_one_way_turnover": "0.5 * L1 weight change",
            "optional_training_penalties": "short-target dual penalty and long/short overlap penalty",
        },
        "source_sha256": source_fingerprint(project_root),
    }
    if cfg.selection_score_path is not None and Path(cfg.selection_score_path).exists():
        score_path = Path(cfg.selection_score_path)
        manifest["selection_score_bundle"] = {
            "path": str(score_path),
            "sha256": sha256_file(score_path),
        }
    if checkpoint_path is not None and checkpoint_path.exists():
        manifest["checkpoint"] = {
            "path": str(checkpoint_path),
            "sha256": sha256_file(checkpoint_path),
        }
    if evaluation_data_path is not None:
        manifest["evaluation_data"] = {
            "path": str(evaluation_data_path),
            "sha256": sha256_file(evaluation_data_path),
        }
    if result_path is not None and result_path.exists():
        manifest["result"] = {
            "path": str(result_path),
            "sha256": sha256_file(result_path),
        }
    return manifest


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Persist a human-readable JSON evidence record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
