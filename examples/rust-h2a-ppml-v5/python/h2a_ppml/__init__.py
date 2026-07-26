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


def default_admm_config() -> dict[str, Any]:
    """Return a mutable JSON-compatible copy of the Rust ADMM defaults."""
    return json.loads(_core.default_admm_config_json())


def default_etwfe_options() -> dict[str, Any]:
    """Return defaults for the ETWFE design, solver, penalty, and VCE."""
    return json.loads(_core.default_etwfe_options_json())


def fit_etwfe(request: dict[str, Any]) -> dict[str, Any]:
    """Fit a weighted linear, fractional-logit, binomial, or Poisson ETWFE model."""
    return json.loads(_core.fit_etwfe_json(json.dumps(request)))


def append_mundlak(
    panel: dict[str, Any], config: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Append active-wave unit and/or period means to a panel design."""
    config_json = None if config is None else json.dumps(config)
    return json.loads(_core.append_mundlak_json(json.dumps(panel), config_json))


def fit_multinomial(
    data: dict[str, Any],
    config: dict[str, Any] | None = None,
    *,
    l1: float = 0.0,
    l2: float = 0.0,
    penalize_intercepts: bool = False,
) -> dict[str, Any]:
    """Fit a weighted softmax QMLE for multinomial or multiple-fractional outcomes."""
    config_json = None if config is None else json.dumps(config)
    return json.loads(
        _core.fit_multinomial_json(
            json.dumps(data), config_json, l1, l2, penalize_intercepts
        )
    )


def fit_bayesian_glm(request: dict[str, Any]) -> dict[str, Any]:
    """Run regularized-horseshoe ADVI, matrix-free LRVB, and optional joint draws."""
    return json.loads(_core.fit_bayesian_glm_json(json.dumps(request)))


def fit_admm(
    data: PreparedData,
    l1_rates: list[float],
    l2_rates: list[float],
    config: dict[str, Any] | None = None,
    *,
    output_path: str | PathLike[str] | None = None,
    include_parameters: bool = False,
) -> dict[str, Any]:
    """Fit the compositional H-2A objective with warm-startable ADMM splitting."""
    config_json = None if config is None else json.dumps(config)
    native_path = None if output_path is None else Path(output_path)
    return json.loads(
        _core.fit_admm_json(
            data,
            l1_rates,
            l2_rates,
            config_json,
            native_path,
            include_parameters,
        )
    )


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
    "append_mundlak",
    "default_config",
    "default_admm_config",
    "default_etwfe_options",
    "fit_etwfe",
    "fit_bayesian_glm",
    "fit_admm",
    "fit_multinomial",
    "prepare",
    "synthetic",
]
