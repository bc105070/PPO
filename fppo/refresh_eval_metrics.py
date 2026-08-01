from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

try:
    from .reporting import compute_eval_metrics
except ImportError:
    package_parent = Path(__file__).resolve().parent.parent
    if str(package_parent) not in sys.path:
        sys.path.insert(0, str(package_parent))
    from fppo.reporting import compute_eval_metrics


def _metric_path(eval_path: Path) -> Path:
    run_dir = eval_path.parent
    main_metric_path = run_dir / "eval_plots" / "eval_metrics.json"
    baseline_metric_path = run_dir / "eval_metrics.json"
    if main_metric_path.exists() or (run_dir / "eval_plots").exists():
        return main_metric_path
    if baseline_metric_path.exists():
        return baseline_metric_path
    raise FileNotFoundError(
        f"Could not identify metric location for {eval_path}; expected an "
        "eval_plots directory or an existing baseline eval_metrics.json."
    )


def refresh_metrics(roots: list[Path]) -> list[Path]:
    refreshed: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        candidates = [root] if root.name == "eval.csv" else root.rglob("eval.csv")
        for eval_path in candidates:
            eval_path = eval_path.resolve()
            if eval_path in seen:
                continue
            seen.add(eval_path)
            frame = pd.read_csv(eval_path)
            metrics = compute_eval_metrics(frame, ann=252.0)
            out_path = _metric_path(eval_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            refreshed.append(out_path)
    return refreshed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recompute backtest metrics from existing eval.csv artifacts."
    )
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    refreshed = refresh_metrics(args.roots)
    print(f"Refreshed {len(refreshed)} metric files.")


if __name__ == "__main__":
    main()
