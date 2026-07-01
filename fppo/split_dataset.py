from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def temporal_split(df: pd.DataFrame, train_ratio: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "timestamp" not in df.columns:
        raise ValueError("Expected a 'timestamp' column for temporal splitting.")
    if not 0.5 <= train_ratio < 1.0:
        raise ValueError("train_ratio must be in [0.5, 1.0).")
    if len(df) < 32:
        raise ValueError("Dataset is too small to split safely.")

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="raise")
    df = df.sort_values("timestamp").reset_index(drop=True)

    split_idx = int(len(df) * train_ratio)
    split_idx = min(max(split_idx, 1), len(df) - 1)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    train_df["timestamp"] = train_df["timestamp"].dt.strftime("%Y-%m-%d")
    test_df["timestamp"] = test_df["timestamp"].dt.strftime("%Y-%m-%d")
    return train_df, test_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Create explicit temporal train/test splits for FPPO.")
    parser.add_argument("--source", type=Path, required=True, help="Full source CSV with a timestamp column.")
    parser.add_argument("--out-dir", type=Path, default=Path("data"), help="Directory to write split CSV files into.")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Fraction of rows assigned to the training split.")
    args = parser.parse_args()

    df = pd.read_csv(args.source)
    train_df, test_df = temporal_split(df, args.train_ratio)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.out_dir / "train.csv"
    test_path = args.out_dir / "test.csv"
    summary_path = args.out_dir / "split_summary.json"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    summary = {
        "source": str(args.source),
        "train_path": str(train_path),
        "test_path": str(test_path),
        "train_ratio": args.train_ratio,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_start": str(train_df["timestamp"].iloc[0]),
        "train_end": str(train_df["timestamp"].iloc[-1]),
        "test_start": str(test_df["timestamp"].iloc[0]),
        "test_end": str(test_df["timestamp"].iloc[-1]),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
