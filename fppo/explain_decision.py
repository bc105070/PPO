from __future__ import annotations

"""Render an auditable explanation for one recorded portfolio decision.

The report links a decision date to executed weights, scorer diagnostics, and
post-settlement accounting while separating ex-ante inputs from realized
outcome fields.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _fmt(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def _asset_names(run_dir: Path, n_assets: int) -> list[str]:
    """Recover model-order ticker names from the evaluation manifest."""
    manifest_path = run_dir / "evaluation_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        names = manifest.get("market_data", {}).get(
            "asset_tickers_in_model_order"
        )
        if names and len(names) == n_assets:
            return [
                name if name is not None else f"asset_{index}"
                for index, name in enumerate(names)
            ]
    return [f"asset_{index}" for index in range(n_assets)]


def explain_decision(
    run_dir: Path,
    date: str,
    *,
    date_column: str = "decision_timestamp",
    top_n: int = 5,
) -> str:
    """Build a Markdown evidence chain for exactly one row in ``eval.csv``."""
    evaluation = pd.read_csv(run_dir / "eval.csv")
    if date_column not in evaluation.columns:
        raise ValueError(f"Column {date_column!r} is absent from eval.csv.")
    # Require one unambiguous row; silently choosing a duplicate would break the
    # evidence chain between the displayed decision and its settled outcome.
    matches = evaluation.index[evaluation[date_column].astype(str) == str(date)]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one row for {date_column}={date!r}, found {len(matches)}."
        )
    row_index = int(matches[0])
    row = evaluation.iloc[row_index]
    weight_columns = sorted(
        (column for column in evaluation.columns if column.startswith("w") and column[1:].isdigit()),
        key=lambda column: int(column[1:]),
    )
    if len(weight_columns) < 2:
        raise ValueError("eval.csv does not contain portfolio weight columns.")

    # w0 is cash; remaining columns are executed risky weights in manifest order.
    risky_weights = row[weight_columns[1:]].to_numpy(dtype=float)
    names = _asset_names(run_dir, len(risky_weights))
    order_long = np.argsort(risky_weights)[::-1]
    order_short = np.argsort(risky_weights)

    lines = [
        f"# Decision explanation: {date}",
        "",
        "## Timing",
        "",
        f"- Decision date: {row.get('decision_timestamp', 'n/a')}",
        f"- Wealth realization date: {row.get('timestamp', 'n/a')}",
        "- State information ends one trading day before the decision date.",
        "",
        "## Portfolio",
        "",
        f"- Cash weight: {_fmt(row.get('w0'))}",
        f"- Executed gross exposure: {_fmt(row.get('executed_gross_exposure', np.abs(risky_weights).sum()))}",
        f"- Executed net exposure: {_fmt(row.get('executed_net_exposure', risky_weights.sum()))}",
        f"- Executed long exposure: {_fmt(row.get('executed_long_exposure', np.maximum(risky_weights, 0.0).sum()))}",
        f"- Executed short exposure: {_fmt(row.get('executed_short_exposure', np.maximum(-risky_weights, 0.0).sum()))}",
        f"- Target-to-execution L1 gap: {_fmt(row.get('target_execution_gap_l1'))}",
        f"- One-way turnover: {_fmt(row.get('turnover_one_way', 0.5 * row.get('turnover', 0.0)))}",
        "",
        f"### Top {top_n} long weights",
        "",
    ]
    for index in order_long[:top_n]:
        lines.append(f"- {names[index]}: {_fmt(risky_weights[index])}")

    lines.extend(["", f"### Top {top_n} short weights", ""])
    short_count = 0
    for index in order_short:
        if risky_weights[index] >= 0.0:
            continue
        lines.append(f"- {names[index]}: {_fmt(risky_weights[index])}")
        short_count += 1
        if short_count >= top_n:
            break
    if short_count == 0:
        lines.append("- No negative executed weights.")

    lines.extend(
        [
            "",
            "## Scorer contribution",
            "",
            f"- Selection signal active: {_fmt(row.get('selection_signal_active'), 0)}",
            f"- Latent-action L1 shift from direct scorer mapping: {_fmt(row.get('selection_action_shift_l1'))}",
            f"- Mean absolute latent-action shift per dimension: {_fmt(row.get('selection_action_shift_mean_abs'))}",
            f"- Target-weight L1 shift from direct scorer mapping: {_fmt(row.get('selection_target_weight_shift_l1'))}",
            f"- Selection IC against the realized next return: {_fmt(row.get('selection_ic'))}",
            f"- Selection RankIC against the realized next return: {_fmt(row.get('selection_rank_ic'))}",
        ]
    )
    signal_active = bool(float(row.get("selection_signal_active", 0.0)) > 0.5)
    score_path = run_dir / "eval_selection_scores.npy"
    if signal_active and score_path.exists():
        scores = np.load(score_path)[row_index]
        score_order = np.argsort(scores)[::-1]
        lines.extend(["", f"### Top {top_n} scorer values", ""])
        for index in score_order[:top_n]:
            lines.append(f"- {names[index]}: {_fmt(scores[index])}")
    elif not signal_active:
        lines.extend(
            [
                "",
                "- Scorer ranking is not applicable because no active cross-sectional signal was used.",
            ]
        )

    lines.extend(
        [
            "",
            "## Realized accounting",
            "",
            f"- Gross multiplier: {_fmt(row.get('gross'), 6)}",
            f"- Transaction cost: {_fmt(row.get('cost_total_rate'), 8)}",
            f"- Net log-wealth term: {_fmt(row.get('log_term'), 6)}",
            f"- Drawdown penalty: {_fmt(row.get('pen_dd'), 6)}",
            f"- Turnover penalty: {_fmt(row.get('pen_turnover'), 6)}",
            f"- Cash penalty: {_fmt(row.get('pen_cash'), 6)}",
            f"- Long/short overlap penalty: {_fmt(row.get('pen_sep'), 6)}",
            f"- Total reward: {_fmt(row.get('reward'), 6)}",
            "",
            "The realized return and IC values are outcome diagnostics. They were not available to the policy when it made the decision.",
            "The scorer-shift diagnostics isolate the direct inference-time mapping while holding the policy output fixed; they do not capture how scorer-assisted training changed the policy parameters.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Explain one recorded FPPO portfolio decision."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--date", required=True)
    parser.add_argument(
        "--date-column",
        choices=["decision_timestamp", "timestamp"],
        default="decision_timestamp",
    )
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    explanation = explain_decision(
        args.run_dir,
        args.date,
        date_column=args.date_column,
        top_n=args.top_n,
    )
    if args.out is None:
        print(explanation, end="")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(explanation, encoding="utf-8")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
