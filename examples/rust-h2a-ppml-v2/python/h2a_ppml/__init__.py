"""Stateful Python façade for the Rust H-2A PPML optimizer."""

from __future__ import annotations

import json
from os import PathLike
from pathlib import Path
from typing import Any

from . import _core

__version__ = _core.__version__
PreparedData = _core.PreparedData


def prepare(data_dir: str | PathLike[str]) -> PreparedData:
    """Project and preprocess the four production Parquet inputs in Rust."""
    return _core.prepare(Path(data_dir))


def synthetic() -> PreparedData:
    """Return the deterministic test fixture used by Rust and Python tests."""
    return _core.synthetic()


def default_config() -> dict[str, Any]:
    """Return a mutable JSON-compatible copy of the Rust defaults."""
    return json.loads(_core.default_config_json())


class BilevelSession:
    """A checkpointable optimizer that advances one or more outer steps at a time."""

    def __init__(
        self,
        data: PreparedData,
        checkpoint_path: str | PathLike[str],
        history_path: str | PathLike[str],
        config: dict[str, Any] | None = None,
        *,
        reset: bool = False,
    ) -> None:
        config_json = None if config is None else json.dumps(config)
        self._native = _core.BilevelSession(
            data,
            Path(checkpoint_path),
            Path(history_path),
            config_json,
            reset,
        )

    @property
    def iteration(self) -> int:
        return self._native.iteration

    @property
    def is_complete(self) -> bool:
        return self._native.is_complete

    def run_steps(self, steps: int = 1) -> list[dict[str, Any]]:
        """Advance up to ``steps`` outer iterations while releasing the GIL."""
        return json.loads(self._native.run_steps(steps))

    def finish(self, output_path: str | PathLike[str] | None = None) -> dict[str, Any]:
        """Refit at the best accepted hyperparameters and optionally write Parquet."""
        native_path = None if output_path is None else Path(output_path)
        return json.loads(self._native.finish(native_path))


__all__ = [
    "BilevelSession",
    "PreparedData",
    "default_config",
    "prepare",
    "synthetic",
]
