from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def write_split_with_history_context(
    master_path: Path,
    split_path: Path,
    out_path: Path,
    history_rows: int,
) -> dict[str, Any]:
    """Prepend pre-split feature history without scoring the history period."""
    if history_rows < 1:
        raise ValueError("history_rows must be positive.")

    master = pd.read_csv(master_path)
    split = pd.read_csv(split_path)
    if list(master.columns) != list(split.columns):
        raise ValueError("Master and split files must have identical columns.")
    if "timestamp" not in master.columns:
        raise ValueError("Market data must contain a timestamp column.")
    if split.empty:
        raise ValueError("Evaluation split must not be empty.")

    master_dates = pd.to_datetime(master["timestamp"], errors="raise")
    split_dates = pd.to_datetime(split["timestamp"], errors="raise")
    if not master_dates.is_monotonic_increasing or master_dates.duplicated().any():
        raise ValueError("Master timestamps must be sorted and unique.")
    if not split_dates.is_monotonic_increasing or split_dates.duplicated().any():
        raise ValueError("Split timestamps must be sorted and unique.")

    index_by_timestamp = {
        timestamp: index for index, timestamp in enumerate(master["timestamp"])
    }
    missing = [
        timestamp
        for timestamp in split["timestamp"]
        if timestamp not in index_by_timestamp
    ]
    if missing:
        raise ValueError(
            f"Split contains timestamps absent from master; first is {missing[0]}."
        )

    first_index = index_by_timestamp[split["timestamp"].iloc[0]]
    last_index = index_by_timestamp[split["timestamp"].iloc[-1]]
    if first_index < history_rows:
        raise ValueError("Master data does not contain enough pre-split history.")

    master_split = master.iloc[first_index : last_index + 1].reset_index(drop=True)
    if not master_split["timestamp"].equals(split["timestamp"].reset_index(drop=True)):
        raise ValueError("Split must be a contiguous timestamp slice of master data.")

    context = master.iloc[first_index - history_rows : last_index + 1].copy()
    context.reset_index(drop=True, inplace=True)
    if context["timestamp"].iloc[history_rows] != split["timestamp"].iloc[0]:
        raise ValueError("Context rows do not align with the first split timestamp.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    context.to_csv(out_path, index=False)
    return {
        "history_rows": history_rows,
        "context_start": str(context["timestamp"].iloc[0]),
        "evaluation_start": str(split["timestamp"].iloc[0]),
        "evaluation_end": str(split["timestamp"].iloc[-1]),
        "evaluation_rows": int(len(split)),
        "context_rows": int(len(context)),
        "master_path": str(master_path),
        "split_path": str(split_path),
        "context_path": str(out_path),
    }
