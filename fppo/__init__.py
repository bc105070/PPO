"""PatchTST-PPO package."""

from importlib import import_module

from .config import Config

__all__ = ["Config", "main", "parse_args", "run_backtest", "train"]


def __getattr__(name: str):
    if name in {"main", "parse_args", "run_backtest", "train"}:
        runner = import_module(".runner", __name__)
        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
