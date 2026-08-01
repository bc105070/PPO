from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, Sequence

import numpy as np
import pandas as pd


ASSET_TICKERS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "GOOG", "NVDA", "META", "BRK-B", "JPM", "V",
    "PG", "XOM", "CVX", "LLY", "AVGO", "HD", "KO", "PEP", "ABBV", "COST",
    "MRK", "MCD", "BAC", "CRM", "PFE", "ADBE", "CSCO", "TMO", "WMT", "DIS",
    "ACN", "NFLX", "ABT", "DHR", "TXN", "NKE", "LIN", "NEE", "PM", "INTC",
    "AMD", "AMGN", "UNH", "IBM", "QCOM", "HON", "CAT", "LOW", "RTX", "COP",
]

MACRO_TICKERS = ["^GSPC", "^VIX", "^TNX", "DX-Y.NYB", "GC=F", "CL=F"]
ASSET_FIELDS = ("open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class DatasetSpec:
    start: str = "2015-01-01"
    end: str = "2026-01-01"
    train_end: str = "2024-01-01"
    valid_end: str = "2025-01-01"
    test_end: str = "2026-01-01"
    label_horizon: int = 5
    auto_adjust: bool = True
    batch_size: int = 1
    max_retries: int = 2
    pause_seconds: float = 15.0
    pause_jitter_seconds: float = 10.0


def _normalize_index(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    idx = pd.to_datetime(out.index, errors="raise")
    if idx.tz is not None:
        idx = idx.tz_convert(None)
    out.index = idx.normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out.columns = [str(column).lower() for column in out.columns]
    return out


def _extract_ticker_frame(batch_df: pd.DataFrame, ticker: str, batch: Sequence[str]) -> pd.DataFrame | None:
    if batch_df.empty:
        return None

    if isinstance(batch_df.columns, pd.MultiIndex):
        level0 = set(map(str, batch_df.columns.get_level_values(0)))
        level1 = set(map(str, batch_df.columns.get_level_values(1)))
        if ticker in level0:
            frame = batch_df[ticker].copy()
        elif ticker in level1:
            frame = batch_df.xs(ticker, axis=1, level=1).copy()
        else:
            return None
    elif len(batch) == 1:
        frame = batch_df.copy()
    else:
        return None

    frame = _normalize_index(frame)
    available = [field for field in ASSET_FIELDS if field in frame.columns]
    if not available:
        return None
    return frame.loc[:, available]


def download_ohlcv(
    tickers: Sequence[str],
    spec: DatasetSpec,
    cache_dir: Path | None = None,
) -> Dict[str, pd.DataFrame]:
    try:
        import yfinance as yf
        from yfinance.exceptions import YFRateLimitError
    except ImportError as exc:
        raise RuntimeError("yfinance is required to download market data.") from exc

    result: Dict[str, pd.DataFrame] = {}
    cache_dir = Path(cache_dir) if cache_dir is not None else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        yf.set_tz_cache_location(str(cache_dir / "yfinance_cache"))
        for ticker in tickers:
            safe_ticker = "".join(char if char.isalnum() else "_" for char in ticker)
            cache_path = cache_dir / (
                f"{safe_ticker}_{spec.start}_{spec.end}_adjusted_{int(spec.auto_adjust)}.csv"
            )
            if cache_path.exists():
                cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
                if not cached.empty:
                    result[ticker] = _normalize_index(cached)

    for start_idx in range(0, len(tickers), spec.batch_size):
        batch = list(tickers[start_idx:start_idx + spec.batch_size])
        request_batch = [ticker for ticker in batch if ticker not in result]
        if not request_batch:
            continue
        print(f"Downloading {request_batch} ({len(result)}/{len(tickers)} cached or complete)", flush=True)
        last_error: Exception | None = None

        for attempt in range(spec.max_retries):
            try:
                downloaded = yf.download(
                    tickers=request_batch,
                    start=spec.start,
                    end=spec.end,
                    interval="1d",
                    group_by="ticker",
                    auto_adjust=spec.auto_adjust,
                    actions=False,
                    threads=False,
                    progress=False,
                    repair=True,
                    timeout=30,
                )
                for ticker in request_batch:
                    frame = _extract_ticker_frame(downloaded, ticker, request_batch)
                    if frame is not None and not frame.empty:
                        result[ticker] = frame
                        if cache_dir is not None:
                            safe_ticker = "".join(char if char.isalnum() else "_" for char in ticker)
                            cache_path = cache_dir / (
                                f"{safe_ticker}_{spec.start}_{spec.end}_adjusted_{int(spec.auto_adjust)}.csv"
                            )
                            frame.to_csv(cache_path)
                if all(ticker in result for ticker in request_batch):
                    last_error = None
                    break
                missing = [ticker for ticker in request_batch if ticker not in result]
                last_error = RuntimeError(f"Yahoo returned no usable data for {missing}")
            except YFRateLimitError as exc:
                raise RuntimeError(
                    "Yahoo Finance rate limit reached. Stop now and rerun later; "
                    "completed ticker files remain cached."
                ) from exc
            except Exception as exc:
                last_error = exc

            if attempt + 1 < spec.max_retries:
                retry_wait = spec.pause_seconds * (2 ** attempt)
                retry_wait += random.uniform(0.0, spec.pause_jitter_seconds)
                print(f"Retrying {request_batch} in {retry_wait:.1f}s", flush=True)
                time.sleep(retry_wait)

        missing = [ticker for ticker in batch if ticker not in result]
        if missing:
            raise RuntimeError(
                f"Failed to download {missing} after {spec.max_retries} attempts"
            ) from last_error
        pause = spec.pause_seconds + random.uniform(0.0, spec.pause_jitter_seconds)
        print(f"Completed {request_batch}; pausing {pause:.1f}s", flush=True)
        time.sleep(pause)

    return result


def _validate_asset_frame(frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
    missing = [field for field in ASSET_FIELDS if field not in frame.columns]
    if missing:
        raise ValueError(f"Ticker {ticker} is missing OHLCV columns: {missing}")
    return _normalize_index(frame.loc[:, list(ASSET_FIELDS)])


def _calendar_from_benchmark(
    assets: Dict[str, pd.DataFrame],
    macros: Dict[str, pd.DataFrame],
    benchmark: str = "^GSPC",
) -> pd.DatetimeIndex:
    if benchmark in macros and not macros[benchmark].empty:
        return _normalize_index(macros[benchmark]).index

    calendar = pd.DatetimeIndex([])
    for frame in assets.values():
        calendar = calendar.union(_normalize_index(frame).index)
    if calendar.empty:
        raise ValueError("No dates were available to construct a market calendar.")
    return calendar.sort_values()


def build_dataset(
    assets: Dict[str, pd.DataFrame],
    macros: Dict[str, pd.DataFrame],
    asset_tickers: Sequence[str] = ASSET_TICKERS,
    macro_tickers: Sequence[str] = MACRO_TICKERS,
) -> tuple[pd.DataFrame, dict]:
    calendar = _calendar_from_benchmark(assets, macros)
    output_columns: dict[str, pd.Series] = {}
    stale_counts: dict[str, int] = {}
    first_valid_dates: dict[str, str] = {}

    for asset_idx, ticker in enumerate(asset_tickers):
        if ticker not in assets:
            raise ValueError(f"Asset ticker missing from download: {ticker}")
        raw = _validate_asset_frame(assets[ticker], ticker)
        observed = raw["close"].reindex(calendar).notna()
        aligned = raw.reindex(calendar)

        price_fields = ["open", "high", "low", "close"]
        aligned.loc[:, price_fields] = aligned.loc[:, price_fields].ffill(limit=3)
        aligned["volume"] = aligned["volume"].where(observed, 0.0)

        for field in ASSET_FIELDS:
            output_columns[f"asset_{asset_idx}_{field}"] = aligned[field]
        returns = aligned["close"].pct_change(fill_method=None)

        valid_close = aligned["close"].dropna()
        if valid_close.empty:
            raise ValueError(f"Ticker {ticker} has no usable close prices.")
        returns.loc[valid_close.index[0]] = 0.0
        output_columns[f"asset_{asset_idx}_return"] = returns
        first_valid_dates[ticker] = valid_close.index[0].strftime("%Y-%m-%d")
        stale_counts[ticker] = int((~observed & aligned["close"].notna()).sum())

    for ticker in macro_tickers:
        if ticker not in macros:
            raise ValueError(f"Macro ticker missing from download: {ticker}")
        frame = _normalize_index(macros[ticker])
        if "close" not in frame.columns:
            raise ValueError(f"Macro ticker {ticker} is missing close.")
        output_columns[f"macro_{ticker}_close"] = frame["close"].reindex(calendar).ffill(limit=5)

    output = pd.DataFrame(output_columns, index=calendar)
    missing_before_drop = int(output.isna().sum().sum())
    rows_before_drop = len(output)
    output = output.dropna(axis=0, how="any").copy()
    if output.empty:
        raise ValueError("No complete rows remain after aligning the fixed stock universe.")

    return_columns = [column for column in output.columns if column.endswith("_return")]
    output.loc[output.index[0], return_columns] = 0.0
    numeric = output.to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise ValueError("Dataset contains non-finite numeric values after cleaning.")

    output.insert(0, "timestamp", output.index.strftime("%Y-%m-%d"))
    output = output.reset_index(drop=True)

    quality = {
        "calendar_rows": int(rows_before_drop),
        "complete_rows": int(len(output)),
        "rows_dropped_for_incomplete_panel": int(rows_before_drop - len(output)),
        "missing_cells_before_drop": missing_before_drop,
        "missing_cells_after_drop": int(output.isna().sum().sum()),
        "duplicate_timestamps": int(output["timestamp"].duplicated().sum()),
        "effective_start": str(output["timestamp"].iloc[0]),
        "effective_end": str(output["timestamp"].iloc[-1]),
        "first_valid_date_by_asset": first_valid_dates,
        "forward_filled_asset_days": stale_counts,
    }
    return output, quality


def split_by_dates(
    frame: pd.DataFrame,
    train_end: str,
    valid_end: str,
    test_end: str,
    label_horizon: int = 5,
) -> tuple[dict[str, pd.DataFrame], dict]:
    if "timestamp" not in frame.columns:
        raise ValueError("Expected a timestamp column.")
    if label_horizon < 0:
        raise ValueError("label_horizon must be non-negative.")

    data = frame.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="raise")
    data = data.sort_values("timestamp").reset_index(drop=True)

    train_end_ts = pd.Timestamp(train_end)
    valid_end_ts = pd.Timestamp(valid_end)
    test_end_ts = pd.Timestamp(test_end)
    if not train_end_ts < valid_end_ts < test_end_ts:
        raise ValueError("Require train_end < valid_end < test_end.")

    raw_train = data[data["timestamp"] < train_end_ts].copy()
    raw_valid = data[
        (data["timestamp"] >= train_end_ts) & (data["timestamp"] < valid_end_ts)
    ].copy()
    test = data[
        (data["timestamp"] >= valid_end_ts) & (data["timestamp"] < test_end_ts)
    ].copy()

    if min(len(raw_train), len(raw_valid), len(test)) == 0:
        raise ValueError("At least one requested date split is empty.")
    if label_horizon >= min(len(raw_train), len(raw_valid)):
        raise ValueError("label_horizon is too large for the train/validation splits.")

    train = raw_train.iloc[: len(raw_train) - label_horizon].copy() if label_horizon else raw_train
    valid = raw_valid.iloc[: len(raw_valid) - label_horizon].copy() if label_horizon else raw_valid

    for split in (train, valid, test):
        split["timestamp"] = split["timestamp"].dt.strftime("%Y-%m-%d")
        split.reset_index(drop=True, inplace=True)

    metadata = {
        "requested_boundaries": {
            "train_end_exclusive": train_end,
            "valid_end_exclusive": valid_end,
            "test_end_exclusive": test_end,
        },
        "label_horizon": int(label_horizon),
        "purged_train_rows": int(len(raw_train) - len(train)),
        "purged_valid_rows": int(len(raw_valid) - len(valid)),
        "splits": {
            name: {
                "rows": int(len(split)),
                "start": str(split["timestamp"].iloc[0]),
                "end": str(split["timestamp"].iloc[-1]),
            }
            for name, split in {"train": train, "valid": valid, "test": test}.items()
        },
    }
    return {"train": train, "valid": valid, "test": test}, metadata


def _ticker_mapping(asset_tickers: Iterable[str]) -> dict:
    return {
        f"asset_{index}": {"ticker": ticker, "index": index}
        for index, ticker in enumerate(asset_tickers)
    }


def write_dataset_bundle(
    master: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    out_dir: Path,
    spec: DatasetSpec,
    quality: dict,
    split_metadata: dict,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    master.to_csv(out_dir / "all_data.csv", index=False)
    for name, split in splits.items():
        split.to_csv(out_dir / f"{name}.csv", index=False)

    (out_dir / "ticker_mapping.json").write_text(
        json.dumps(
            {
                "assets": _ticker_mapping(ASSET_TICKERS),
                "macro_tickers": MACRO_TICKERS,
                "survivorship_bias_warning": (
                    "This is a fixed universe of current large-cap stocks and is not point-in-time "
                    "index membership. Historical results may contain survivorship bias."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "data_quality_report.json").write_text(
        json.dumps(
            {
                "dataset_spec": asdict(spec),
                "asset_count": len(ASSET_TICKERS),
                "macro_count": len(MACRO_TICKERS),
                "column_count": int(len(master.columns)),
                "quality": quality,
                "split": split_metadata,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download, audit, and split the fixed-universe FPPO market dataset."
    )
    parser.add_argument("--start", default=DatasetSpec.start)
    parser.add_argument("--end", default=DatasetSpec.end, help="Exclusive Yahoo end date.")
    parser.add_argument("--train-end", default=DatasetSpec.train_end)
    parser.add_argument("--valid-end", default=DatasetSpec.valid_end)
    parser.add_argument("--test-end", default=DatasetSpec.test_end)
    parser.add_argument("--label-horizon", type=int, default=DatasetSpec.label_horizon)
    parser.add_argument("--out-dir", type=Path, default=Path("data/market_2015_2025"))
    parser.add_argument(
        "--source-csv",
        type=Path,
        default=None,
        help="Audit and split an existing master CSV instead of downloading.",
    )
    parser.add_argument("--no-auto-adjust", action="store_true")
    parser.add_argument("--batch-size", type=int, default=DatasetSpec.batch_size)
    parser.add_argument("--max-retries", type=int, default=DatasetSpec.max_retries)
    parser.add_argument("--pause-seconds", type=float, default=DatasetSpec.pause_seconds)
    parser.add_argument(
        "--pause-jitter-seconds",
        type=float,
        default=DatasetSpec.pause_jitter_seconds,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = DatasetSpec(
        start=args.start,
        end=args.end,
        train_end=args.train_end,
        valid_end=args.valid_end,
        test_end=args.test_end,
        label_horizon=args.label_horizon,
        auto_adjust=not args.no_auto_adjust,
        batch_size=args.batch_size,
        max_retries=args.max_retries,
        pause_seconds=args.pause_seconds,
        pause_jitter_seconds=args.pause_jitter_seconds,
    )

    if args.source_csv is not None:
        master = pd.read_csv(args.source_csv)
        quality = {
            "source_csv": str(args.source_csv),
            "complete_rows": int(len(master)),
            "missing_cells_after_drop": int(master.isna().sum().sum()),
            "duplicate_timestamps": int(master["timestamp"].duplicated().sum()),
            "effective_start": str(master["timestamp"].iloc[0]),
            "effective_end": str(master["timestamp"].iloc[-1]),
        }
    else:
        cache_dir = args.out_dir / "download_cache"
        assets = download_ohlcv(ASSET_TICKERS, spec, cache_dir=cache_dir)
        macros = download_ohlcv(MACRO_TICKERS, spec, cache_dir=cache_dir)
        master, quality = build_dataset(assets, macros)

    splits, split_metadata = split_by_dates(
        master,
        train_end=spec.train_end,
        valid_end=spec.valid_end,
        test_end=spec.test_end,
        label_horizon=spec.label_horizon,
    )
    write_dataset_bundle(master, splits, args.out_dir, spec, quality, split_metadata)

    summary = {
        "out_dir": str(args.out_dir),
        "master_rows": int(len(master)),
        "master_start": str(master["timestamp"].iloc[0]),
        "master_end": str(master["timestamp"].iloc[-1]),
        **split_metadata["splits"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
