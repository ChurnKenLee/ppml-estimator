"""Typed estimator façade and safe persistence."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
import zipfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from . import _core
from ._dataset import FactorizedDataset, FormulaSchema
from ._exceptions import BackendError, DataValidationError, FormulaError, PersistenceError

_MODEL_FORMAT = "ppml-estimator-model"
_MODEL_FORMAT_VERSION = 1
_MAX_ARCHIVE_MEMBER = 512 << 20
_MAX_ARCHIVE_TOTAL = 1 << 30
_MODEL_PAYLOAD_NAMES = frozenset(
    {
        "schema.json",
        "model.json",
        "coefficients.f64",
        "training_predictions.f64",
        "training_membership_predictions.f64",
        "l1_features.f64",
        "l2_features.f64",
    }
)

Penalty = float | Mapping[int, float]


def _as_f64_buffer(values: np.ndarray | list[float]) -> bytes:
    return np.asarray(values, dtype="<f8").tobytes(order="C")


def _from_f64_buffer(value: bytes) -> np.ndarray:
    if len(value) % 8:
        raise PersistenceError("f64 buffer length is not divisible by eight")
    return np.frombuffer(value, dtype="<f8").astype(np.float64, copy=True)


def _archive_info(name: str) -> zipfile.ZipInfo:
    # A fixed DOS timestamp makes archives reproducible and avoids SOURCE_DATE_EPOCH
    # values that fall just before ZIP's 1980 lower bound in negative time zones.
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o600 << 16
    return info


def available_devices() -> list[dict[str, Any]]:
    """Return WGPU adapters in automatic-selection order."""
    try:
        result = json.loads(_core.available_devices())
    except Exception as error:
        raise BackendError(f"enumerating WGPU adapters: {error}") from error
    return [dict(device) for device in result]


def _validate_choice(name: str, value: str, choices: set[str]) -> None:
    if value not in choices:
        rendered = ", ".join(repr(choice) for choice in sorted(choices))
        raise ValueError(f"{name} must be one of {rendered}")


def _validate_positive_number(name: str, value: Any, *, allow_zero: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    valid = math.isfinite(number) and (number >= 0.0 if allow_zero else number > 0.0)
    if not valid:
        qualifier = "nonnegative" if allow_zero else "strictly positive"
        raise ValueError(f"{name} must be finite and {qualifier}")
    return number


def _normalize_penalty_input(value: Penalty, *, name: str) -> float | dict[int, float]:
    if isinstance(value, Mapping):
        normalized: dict[int, float] = {}
        for key, rate in value.items():
            if isinstance(key, bool) or not isinstance(key, int):
                raise TypeError(f"{name} mapping keys must be integer interaction orders")
            if key < 0 or key > 3:
                raise ValueError(f"{name} mapping order {key} is outside 0..3")
            normalized[int(key)] = _validate_positive_number(
                f"{name}[{key}]", rate, allow_zero=True
            )
        return normalized
    return _validate_positive_number(name, value, allow_zero=True)


def _serialize_penalty(value: float | dict[int, float]) -> float | dict[str, float]:
    if isinstance(value, dict):
        return {str(order): rate for order, rate in value.items()}
    return value


def _deserialize_penalty(value: Any) -> Penalty:
    if isinstance(value, dict):
        return {int(order): float(rate) for order, rate in value.items()}
    return float(value)


class PPMLElasticNet:
    """Factorized PPML estimator with order-specific elastic-net penalties."""

    def __init__(
        self,
        l1: Penalty,
        l2: Penalty,
        *,
        tuning: str = "fixed",
        heredity: str = "none",
        backend: str = "auto",
        device: str | int | None = None,
        hessian: str = "fisher",
        max_iter: int = 500,
        tol: float = 1e-6,
        initial_lipschitz: float = 1.0,
        backtracking_growth: float = 1.5,
        max_backtracking_steps: int = 40,
        warm_start: bool = False,
        alo_max_iter: int = 8,
        alo_tol: float = 1e-3,
        alo_learning_rate: float = 0.05,
        alo_backtracking_steps: int = 4,
        alo_hutchinson_samples: int = 4,
        alo_damping: float = 0.1,
        random_state: int = 42,
        checkpoint_path: str | os.PathLike[str] | None = None,
        checkpoint_every: int = 25,
        resume: bool = False,
    ) -> None:
        _validate_choice("tuning", tuning, {"alo", "fixed"})
        _validate_choice("heredity", heredity, {"none", "strong"})
        _validate_choice("backend", backend, {"auto", "cpu", "gpu"})
        _validate_choice("hessian", hessian, {"fisher", "observed"})
        if device is not None and backend == "cpu":
            raise ValueError("device cannot be set when backend='cpu'")
        if hessian == "observed" and backend == "gpu":
            raise ValueError("the observed Hessian requires the f64 CPU backend")
        if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter <= 0:
            raise ValueError("max_iter must be a positive integer")
        if (
            isinstance(max_backtracking_steps, bool)
            or not isinstance(max_backtracking_steps, int)
            or max_backtracking_steps <= 0
        ):
            raise ValueError("max_backtracking_steps must be a positive integer")
        if isinstance(alo_max_iter, bool) or not isinstance(alo_max_iter, int) or alo_max_iter <= 0:
            raise ValueError("alo_max_iter must be a positive integer")
        if (
            isinstance(alo_backtracking_steps, bool)
            or not isinstance(alo_backtracking_steps, int)
            or alo_backtracking_steps < 0
        ):
            raise ValueError("alo_backtracking_steps must be a nonnegative integer")
        if (
            isinstance(alo_hutchinson_samples, bool)
            or not isinstance(alo_hutchinson_samples, int)
            or alo_hutchinson_samples <= 0
        ):
            raise ValueError("alo_hutchinson_samples must be a positive integer")
        if (
            isinstance(checkpoint_every, bool)
            or not isinstance(checkpoint_every, int)
            or checkpoint_every < 0
        ):
            raise ValueError("checkpoint_every must be a nonnegative integer")

        self.l1 = _normalize_penalty_input(l1, name="l1")
        self.l2 = _normalize_penalty_input(l2, name="l2")
        self.tuning = tuning
        self.heredity = heredity
        self.backend = backend
        self.device = None if device is None else str(device)
        self.hessian = hessian
        self.max_iter = max_iter
        self.tol = _validate_positive_number("tol", tol, allow_zero=False)
        self.initial_lipschitz = _validate_positive_number(
            "initial_lipschitz", initial_lipschitz, allow_zero=False
        )
        self.backtracking_growth = _validate_positive_number(
            "backtracking_growth", backtracking_growth, allow_zero=False
        )
        if self.backtracking_growth <= 1.0:
            raise ValueError("backtracking_growth must be greater than one")
        self.max_backtracking_steps = max_backtracking_steps
        self.warm_start = bool(warm_start)
        self.alo_max_iter = alo_max_iter
        self.alo_tol = _validate_positive_number("alo_tol", alo_tol, allow_zero=False)
        self.alo_learning_rate = _validate_positive_number(
            "alo_learning_rate", alo_learning_rate, allow_zero=False
        )
        self.alo_backtracking_steps = alo_backtracking_steps
        self.alo_hutchinson_samples = alo_hutchinson_samples
        self.alo_damping = _validate_positive_number("alo_damping", alo_damping, allow_zero=True)
        if isinstance(random_state, bool) or not isinstance(random_state, int):
            raise TypeError("random_state must be an integer")
        self.random_state = random_state
        self.checkpoint_path = None if checkpoint_path is None else Path(checkpoint_path)
        self.checkpoint_every = checkpoint_every
        self.resume = bool(resume)

    def _check_fitted(self) -> None:
        if not hasattr(self, "coef_"):
            raise RuntimeError("PPMLElasticNet is not fitted")

    @staticmethod
    def available_devices() -> list[dict[str, Any]]:
        """Return WGPU adapters in automatic-selection order."""
        return available_devices()

    def _refresh_summary_attributes(self) -> None:
        self.predictions_ = self.training_predictions_
        self.membership_predictions_ = self.training_membership_predictions_
        self.objective_history_ = np.asarray(
            self.convergence_report_["objective_history"],
            dtype=np.float64,
        )
        self.objective_ = float(self.convergence_report_["objective"])
        self.n_iter_ = int(self.convergence_report_["iterations"])
        inner_converged = bool(self.convergence_report_["converged"])
        self.converged_ = inner_converged and (
            self.alo_report_ is None or bool(self.alo_report_["converged"])
        )
        self.is_fitted_ = True

    def _rate_mapping(
        self,
        value: float | dict[int, float],
        orders: tuple[int, ...],
        *,
        name: str,
    ) -> dict[int, float]:
        if isinstance(value, dict):
            keys = set(value)
            required = set(orders)
            missing = required.difference(keys)
            extra = keys.difference(required)
            if missing or extra:
                details: list[str] = []
                if missing:
                    details.append("missing " + ", ".join(map(str, sorted(missing))))
                if extra:
                    details.append("unused " + ", ".join(map(str, sorted(extra))))
                raise ValueError(
                    f"{name} mapping must cover every present order ({'; '.join(details)})"
                )
            rates = {order: value[order] for order in orders}
        else:
            rates = {order: float(value) for order in orders}
        if self.tuning == "alo":
            for order, rate in rates.items():
                if rate <= 0.0:
                    raise ValueError(f"{name}[{order}] must be strictly positive when tuning='alo'")
        return rates

    @staticmethod
    def _feature_rates(
        dataset: FactorizedDataset,
        rates: Mapping[int, float],
    ) -> np.ndarray:
        return np.asarray(
            [0.0 if order < 0 else rates[order] for order in dataset.feature_orders],
            dtype=np.float64,
        )

    def _select_backend(self) -> tuple[str, str, dict[str, Any] | None, str | None]:
        if self.hessian == "observed":
            return "cpu", "f64", None, None
        if self.backend == "cpu":
            return "cpu", "f64", None, None
        if self.backend == "gpu":
            try:
                info = json.loads(_core.preflight_device(self.device, False))
            except Exception as error:
                raise BackendError(f"initializing requested WGPU backend: {error}") from error
            return "gpu", "f32", dict(info), None
        try:
            info = json.loads(_core.preflight_device(self.device, True))
        except Exception as error:
            return "cpu", "f64", None, str(error)
        return "gpu", "f32", dict(info), None

    def _native_config(self, precision: str, gpu_device: str | None) -> str:
        return json.dumps(
            {
                "max_iterations": self.max_iter,
                "tolerance": self.tol,
                "initial_lipschitz": self.initial_lipschitz,
                "backtracking_growth": self.backtracking_growth,
                "max_backtracking_steps": self.max_backtracking_steps,
                "heredity": self.heredity,
                "precision": precision,
                "gpu_device": gpu_device,
            },
            separators=(",", ":"),
        )

    def _alo_config(self) -> str:
        return json.dumps(
            {
                "hutchinson_samples": self.alo_hutchinson_samples,
                "relative_tolerance": min(1e-4, self.alo_tol * 0.1),
                "absolute_tolerance": 1e-7,
                "max_steps": max(100, self.max_iter),
                "damping": self.alo_damping,
                "active_threshold": 1e-7,
                "random_seed": self.random_state,
                "hessian": self.hessian,
            },
            separators=(",", ":"),
        )

    def _fit_once(
        self,
        dataset: FactorizedDataset,
        l1: Mapping[int, float],
        l2: Mapping[int, float],
        precision: str,
        gpu_device: str | None,
        initial: np.ndarray | None,
        *,
        resume: bool,
        checkpoint: bool,
    ) -> tuple[Any, np.ndarray, np.ndarray]:
        l1_features = self._feature_rates(dataset, l1)
        l2_features = self._feature_rates(dataset, l2)
        native = _core.fit(
            dataset._native,
            _as_f64_buffer(l1_features),
            _as_f64_buffer(l2_features),
            self._native_config(precision, gpu_device),
            None if initial is None else _as_f64_buffer(initial),
            self.checkpoint_path if checkpoint else None,
            self.checkpoint_every if checkpoint else 0,
            resume if checkpoint else False,
        )
        return native, l1_features, l2_features

    @staticmethod
    def _native_arrays(native: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            _from_f64_buffer(native.coefficients),
            _from_f64_buffer(native.predictions),
            _from_f64_buffer(native.membership_predictions),
            _from_f64_buffer(native.objective_history),
        )

    def _evaluate_alo(
        self,
        dataset: FactorizedDataset,
        coefficients: np.ndarray,
        l2_features: np.ndarray,
        precision: str,
    ) -> dict[str, Any]:
        native = _core.evaluate_alo(
            dataset._native,
            _as_f64_buffer(coefficients),
            _as_f64_buffer(l2_features),
            precision,
            self._alo_config(),
        )
        return dict(json.loads(native.report_json))

    def fit(self, dataset: FactorizedDataset) -> PPMLElasticNet:
        """Fit fixed penalties or tune them by generalized ALO."""
        if not isinstance(dataset, FactorizedDataset):
            raise TypeError("fit expects a FactorizedDataset")
        if self.heredity == "strong":
            incomplete = []
            for feature in dataset.schema.features:
                categorical_order = len(feature.categorical)
                expected_parents = (
                    categorical_order + 1
                    if feature.numeric is not None and categorical_order
                    else categorical_order
                    if categorical_order > 1
                    else 0
                )
                if len(feature.parents) != expected_parents:
                    incomplete.append(feature.name)
            if incomplete:
                raise FormulaError(
                    "strong heredity requires every encoded interaction parent in the formula; "
                    "missing parents for: " + ", ".join(incomplete)
                )
        started = time.perf_counter()
        selected_backend, precision, device, fallback_reason = self._select_backend()
        gpu_device = None if device is None else str(device["index"])
        backend_finished = time.perf_counter()
        l1 = self._rate_mapping(self.l1, dataset.present_orders, name="l1")
        l2 = self._rate_mapping(self.l2, dataset.present_orders, name="l2")
        initial: np.ndarray | None = None
        if self.warm_start and hasattr(self, "coef_"):
            if getattr(self, "_design_hash", None) != dataset.schema.design_hash:
                raise DataValidationError("warm-start model schema does not match the new dataset")
            initial = np.asarray(self.coef_, dtype=np.float64)

        alo_report: dict[str, Any] | None = None
        if self.tuning == "fixed":
            native, l1_features, l2_features = self._fit_once(
                dataset,
                l1,
                l2,
                precision,
                gpu_device,
                initial,
                resume=self.resume,
                checkpoint=True,
            )
            coefficients, predictions, membership_predictions, objective_history = (
                self._native_arrays(native)
            )
            convergence = dict(json.loads(native.report_json))
        else:
            current_l1 = dict(l1)
            current_l2 = dict(l2)
            native, l1_features, l2_features = self._fit_once(
                dataset,
                current_l1,
                current_l2,
                precision,
                gpu_device,
                initial,
                resume=self.resume,
                checkpoint=True,
            )
            current_coef, current_predictions, current_memberships, current_history = (
                self._native_arrays(native)
            )
            current_convergence = dict(json.loads(native.report_json))
            current_meta = self._evaluate_alo(dataset, current_coef, l2_features, precision)
            best = (
                float(current_meta["alo_score"]),
                dict(current_l1),
                dict(current_l2),
                native,
                current_coef,
                current_predictions,
                current_memberships,
                current_history,
                current_convergence,
                current_meta,
                l1_features,
                l2_features,
            )
            steps: list[dict[str, Any]] = []
            outer_converged = False
            for iteration in range(self.alo_max_iter):
                order_positions = {
                    int(order): position for position, order in enumerate(current_meta["orders"])
                }
                grad_l1 = {
                    order: float(current_meta["grad_l1"][order_positions[order]])
                    for order in dataset.present_orders
                }
                grad_l2 = {
                    order: float(current_meta["grad_l2"][order_positions[order]])
                    for order in dataset.present_orders
                }
                accepted = False
                selected_backtrack = self.alo_backtracking_steps
                candidate_payload: tuple[Any, ...] | None = None
                max_log_change = 0.0
                for backtrack in range(self.alo_backtracking_steps + 1):
                    step = self.alo_learning_rate * (0.5**backtrack)
                    candidate_l1 = {
                        order: max(
                            1e-10,
                            math.exp(
                                math.log(current_l1[order])
                                - step * grad_l1[order] * current_l1[order]
                            ),
                        )
                        for order in dataset.present_orders
                    }
                    candidate_l2 = {
                        order: max(
                            1e-10,
                            math.exp(
                                math.log(current_l2[order])
                                - step * grad_l2[order] * current_l2[order]
                            ),
                        )
                        for order in dataset.present_orders
                    }
                    candidate_native, candidate_l1_features, candidate_l2_features = self._fit_once(
                        dataset,
                        candidate_l1,
                        candidate_l2,
                        precision,
                        gpu_device,
                        current_coef,
                        resume=False,
                        checkpoint=False,
                    )
                    (
                        candidate_coef,
                        candidate_predictions,
                        candidate_memberships,
                        candidate_history,
                    ) = self._native_arrays(candidate_native)
                    candidate_convergence = dict(json.loads(candidate_native.report_json))
                    candidate_meta = self._evaluate_alo(
                        dataset,
                        candidate_coef,
                        candidate_l2_features,
                        precision,
                    )
                    if (
                        float(candidate_meta["alo_score"])
                        <= float(current_meta["alo_score"]) + 1e-10
                    ):
                        accepted = True
                        selected_backtrack = backtrack
                        candidate_payload = (
                            candidate_l1,
                            candidate_l2,
                            candidate_native,
                            candidate_coef,
                            candidate_predictions,
                            candidate_memberships,
                            candidate_history,
                            candidate_convergence,
                            candidate_meta,
                            candidate_l1_features,
                            candidate_l2_features,
                        )
                        max_log_change = max(
                            [
                                abs(math.log(candidate_l1[order]) - math.log(current_l1[order]))
                                for order in dataset.present_orders
                            ]
                            + [
                                abs(math.log(candidate_l2[order]) - math.log(current_l2[order]))
                                for order in dataset.present_orders
                            ]
                            + [0.0]
                        )
                        break
                steps.append(
                    {
                        "iteration": iteration + 1,
                        "accepted": accepted,
                        "backtracks": selected_backtrack,
                        "alo_before": float(current_meta["alo_score"]),
                        "alo_after": (
                            float(candidate_payload[8]["alo_score"])
                            if candidate_payload is not None
                            else float(current_meta["alo_score"])
                        ),
                        "l1": dict(current_l1)
                        if candidate_payload is None
                        else dict(candidate_payload[0]),
                        "l2": dict(current_l2)
                        if candidate_payload is None
                        else dict(candidate_payload[1]),
                    }
                )
                if not accepted or candidate_payload is None:
                    break
                (
                    current_l1,
                    current_l2,
                    native,
                    current_coef,
                    current_predictions,
                    current_memberships,
                    current_history,
                    current_convergence,
                    current_meta,
                    l1_features,
                    l2_features,
                ) = candidate_payload
                if float(current_meta["alo_score"]) < best[0]:
                    best = (
                        float(current_meta["alo_score"]),
                        dict(current_l1),
                        dict(current_l2),
                        native,
                        current_coef,
                        current_predictions,
                        current_memberships,
                        current_history,
                        current_convergence,
                        current_meta,
                        l1_features,
                        l2_features,
                    )
                if max_log_change <= self.alo_tol:
                    outer_converged = True
                    break
            (
                best_score,
                l1,
                l2,
                native,
                coefficients,
                predictions,
                membership_predictions,
                objective_history,
                convergence,
                best_meta,
                l1_features,
                l2_features,
            ) = best
            alo_report = {
                "converged": outer_converged,
                "iterations": len(steps),
                "best_alo": best_score,
                "steps": steps,
                "final_meta": best_meta,
            }

        finished = time.perf_counter()
        self.coef_ = coefficients
        self.feature_names_ = np.asarray(dataset.feature_names, dtype=object)
        self.training_predictions_ = predictions
        self.training_membership_predictions_ = membership_predictions
        self.selected_l1_ = dict(l1)
        self.selected_l2_ = dict(l2)
        self.selected_rates_ = {"l1": dict(l1), "l2": dict(l2)}
        self.convergence_report_ = convergence
        self.convergence_report_["objective_history"] = objective_history.tolist()
        self.alo_report_ = alo_report
        self.timings_ = {
            "backend_initialization_seconds": backend_finished - started,
            "fit_seconds": finished - backend_finished,
            "total_seconds": finished - started,
        }
        self.dimensions_ = dict(dataset.dimensions)
        self.backend_ = selected_backend
        self.device_ = device
        self.precision_ = precision
        self.metadata_ = {
            "backend": selected_backend,
            "device": device,
            "precision": precision,
            "hessian": self.hessian,
            "auto_fallback_reason": fallback_reason,
            "data_fingerprint": dataset.fingerprint,
            "schema_hash": dataset.schema.design_hash,
            "predictor_clip": dataset.schema.predictor_clip,
        }
        self.schema_ = dataset.schema
        self.reference_levels_ = dataset.reference_levels
        self._training_data = dataset
        self._design_hash = dataset.schema.design_hash
        self._l1_features = l1_features
        self._l2_features = l2_features
        self._refresh_summary_attributes()
        return self

    def _prediction_data(
        self,
        dataset: FactorizedDataset | None,
        *,
        groups: Any | None,
        components: Any | None,
        memberships: Any | None,
    ) -> FactorizedDataset:
        self._check_fitted()
        frames_supplied = any(value is not None for value in (groups, components, memberships))
        if dataset is not None and frames_supplied:
            raise TypeError("pass either a FactorizedDataset or three normalized frames, not both")
        if dataset is not None:
            if not isinstance(dataset, FactorizedDataset):
                raise TypeError("dataset must be a FactorizedDataset")
            if dataset.schema.design_hash != self._design_hash:
                raise DataValidationError(
                    "prediction dataset schema does not match the fitted model"
                )
            return dataset
        if not all(value is not None for value in (groups, components, memberships)):
            raise TypeError("prediction requires a dataset or groups, components, and memberships")
        return FactorizedDataset._from_schema(groups, components, memberships, self.schema_)

    def _native_prediction(self, dataset: FactorizedDataset) -> Any:
        gpu_device = (
            str(self.device_["index"])
            if self.backend_ == "gpu" and self.device_ is not None
            else None
        )
        return _core.predict(
            dataset._native,
            _as_f64_buffer(self.coef_),
            self.precision_,
            gpu_device,
        )

    def predict(
        self,
        dataset: FactorizedDataset | None = None,
        *,
        groups: Any | None = None,
        components: Any | None = None,
        memberships: Any | None = None,
    ) -> np.ndarray:
        """Predict group means for prepared data or new normalized frames."""
        prepared = self._prediction_data(
            dataset,
            groups=groups,
            components=components,
            memberships=memberships,
        )
        return _from_f64_buffer(self._native_prediction(prepared).groups)

    def predict_memberships(
        self,
        dataset: FactorizedDataset | None = None,
        *,
        groups: Any | None = None,
        components: Any | None = None,
        memberships: Any | None = None,
    ) -> np.ndarray:
        """Predict exposed membership contributions in canonical group order."""
        prepared = self._prediction_data(
            dataset,
            groups=groups,
            components=components,
            memberships=memberships,
        )
        return _from_f64_buffer(self._native_prediction(prepared).memberships)

    def _diagnostics(
        self,
        dataset: FactorizedDataset,
        vector: np.ndarray,
        *,
        hessian: str | None = None,
    ) -> dict[str, Any]:
        """Return objective, smooth gradient, and HVP for numerical tests."""
        self._check_fitted()
        mode = self.hessian if hessian is None else hessian
        _validate_choice("hessian", mode, {"fisher", "observed"})
        native = _core.diagnostics(
            dataset._native,
            _as_f64_buffer(self.coef_),
            _as_f64_buffer(self._l1_features),
            _as_f64_buffer(self._l2_features),
            _as_f64_buffer(np.asarray(vector, dtype=np.float64)),
            self.precision_,
            mode,
            (
                str(self.device_["index"])
                if self.backend_ == "gpu" and self.device_ is not None
                else None
            ),
        )
        return {
            "objective": float(native.objective),
            "gradient": _from_f64_buffer(native.gradient),
            "hvp": _from_f64_buffer(native.hvp),
        }

    def _constructor_state(self) -> dict[str, Any]:
        return {
            "l1": _serialize_penalty(self.l1),
            "l2": _serialize_penalty(self.l2),
            "tuning": self.tuning,
            "heredity": self.heredity,
            "backend": self.backend,
            "device": self.device,
            "hessian": self.hessian,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "initial_lipschitz": self.initial_lipschitz,
            "backtracking_growth": self.backtracking_growth,
            "max_backtracking_steps": self.max_backtracking_steps,
            "warm_start": self.warm_start,
            "alo_max_iter": self.alo_max_iter,
            "alo_tol": self.alo_tol,
            "alo_learning_rate": self.alo_learning_rate,
            "alo_backtracking_steps": self.alo_backtracking_steps,
            "alo_hutchinson_samples": self.alo_hutchinson_samples,
            "alo_damping": self.alo_damping,
            "random_state": self.random_state,
            "checkpoint_path": None,
            "checkpoint_every": self.checkpoint_every,
            "resume": False,
        }

    def save(self, path: str | os.PathLike[str]) -> None:
        """Atomically save a checksummed, non-pickle model archive."""
        self._check_fitted()
        destination = Path(path)
        if destination.exists() and destination.is_dir():
            raise IsADirectoryError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payloads = {
            "schema.json": json.dumps(
                self.schema_.to_dict(),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode(),
            "model.json": json.dumps(
                {
                    "constructor": self._constructor_state(),
                    "selected_l1": self.selected_l1_,
                    "selected_l2": self.selected_l2_,
                    "convergence_report": self.convergence_report_,
                    "alo_report": self.alo_report_,
                    "timings": self.timings_,
                    "dimensions": self.dimensions_,
                    "metadata": self.metadata_,
                    "backend": self.backend_,
                    "device": self.device_,
                    "precision": self.precision_,
                    "reference_levels": self.reference_levels_,
                },
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode(),
            "coefficients.f64": _as_f64_buffer(self.coef_),
            "training_predictions.f64": _as_f64_buffer(self.training_predictions_),
            "training_membership_predictions.f64": _as_f64_buffer(
                self.training_membership_predictions_
            ),
            "l1_features.f64": _as_f64_buffer(self._l1_features),
            "l2_features.f64": _as_f64_buffer(self._l2_features),
        }
        manifest = {
            "format": _MODEL_FORMAT,
            "format_version": _MODEL_FORMAT_VERSION,
            "package_version": _core.__version__,
            "members": {
                name: {
                    "sha256": hashlib.sha256(value).hexdigest(),
                    "size": len(value),
                }
                for name, value in payloads.items()
            },
        }
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as temporary_handle:
            temporary = Path(temporary_handle.name)
        try:
            with zipfile.ZipFile(
                temporary,
                mode="w",
                compression=zipfile.ZIP_DEFLATED,
                compresslevel=6,
            ) as archive:
                archive.writestr(
                    _archive_info("manifest.json"),
                    json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode(),
                )
                for name, value in payloads.items():
                    archive.writestr(_archive_info(name), value)
            with temporary.open("rb") as file:
                os.fsync(file.fileno())
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        backend: str = "auto",
        device: str | int | None = None,
    ) -> PPMLElasticNet:
        """Load a verified archive and select a runtime prediction backend."""
        _validate_choice("backend", backend, {"auto", "cpu", "gpu"})
        if device is not None and backend == "cpu":
            raise ValueError("device cannot be set when backend='cpu'")
        source = Path(path)
        try:
            with zipfile.ZipFile(source, mode="r") as archive:
                names = archive.namelist()
                if len(names) != len(set(names)):
                    raise PersistenceError("model archive contains duplicate members")
                for name in names:
                    member_path = PurePosixPath(name)
                    if (
                        member_path.is_absolute()
                        or ".." in member_path.parts
                        or member_path.as_posix() != name
                        or "\\" in name
                    ):
                        raise PersistenceError(
                            f"model archive contains unsafe member name {name!r}"
                        )
                if "manifest.json" not in names:
                    raise PersistenceError("model archive has no manifest")
                if archive.getinfo("manifest.json").file_size > 1 << 20:
                    raise PersistenceError("model manifest is unreasonably large")
                manifest_bytes = archive.read("manifest.json")
                manifest = json.loads(manifest_bytes)
                if not isinstance(manifest, dict):
                    raise PersistenceError("model manifest is not a JSON object")
                if (
                    manifest.get("format") != _MODEL_FORMAT
                    or manifest.get("format_version") != _MODEL_FORMAT_VERSION
                ):
                    raise PersistenceError("unsupported model archive format")
                members = manifest.get("members")
                if not isinstance(members, dict) or set(members) != _MODEL_PAYLOAD_NAMES:
                    raise PersistenceError("model archive has an incompatible payload schema")
                expected = {"manifest.json", *members}
                if set(names) != expected:
                    raise PersistenceError("model archive member list does not match manifest")
                payloads: dict[str, bytes] = {}
                total_size = 0
                for name, metadata in members.items():
                    if not isinstance(metadata, dict):
                        raise PersistenceError(f"model member {name!r} metadata is invalid")
                    size = int(metadata["size"])
                    if size < 0 or size > _MAX_ARCHIVE_MEMBER:
                        raise PersistenceError(f"model member {name!r} has an invalid size")
                    total_size += size
                    if total_size > _MAX_ARCHIVE_TOTAL:
                        raise PersistenceError("model archive payload is unreasonably large")
                    info = archive.getinfo(name)
                    if info.file_size != size:
                        raise PersistenceError(f"model member {name!r} size mismatch")
                    value = archive.read(name)
                    if hashlib.sha256(value).hexdigest() != metadata["sha256"]:
                        raise PersistenceError(f"model member {name!r} checksum mismatch")
                    payloads[name] = value
        except PersistenceError:
            raise
        except (
            OSError,
            KeyError,
            OverflowError,
            TypeError,
            ValueError,
            zipfile.BadZipFile,
        ) as error:
            raise PersistenceError(f"reading model archive {source}: {error}") from error

        try:
            schema = FormulaSchema.from_dict(json.loads(payloads["schema.json"]))
            state = json.loads(payloads["model.json"])
            constructor = dict(state["constructor"])
            constructor["l1"] = _deserialize_penalty(constructor["l1"])
            constructor["l2"] = _deserialize_penalty(constructor["l2"])
            constructor["backend"] = backend
            constructor["device"] = None if device is None else str(device)
            model = cls(**constructor)
            selected_backend, precision, runtime_device, fallback_reason = model._select_backend()
            coefficients = _from_f64_buffer(payloads["coefficients.f64"])
            if len(coefficients) != len(schema.features):
                raise PersistenceError("coefficient count does not match formula schema")
            model.coef_ = coefficients
            model.feature_names_ = np.asarray(schema.feature_names, dtype=object)
            model.training_predictions_ = _from_f64_buffer(payloads["training_predictions.f64"])
            model.training_membership_predictions_ = _from_f64_buffer(
                payloads["training_membership_predictions.f64"]
            )
            model._l1_features = _from_f64_buffer(payloads["l1_features.f64"])
            model._l2_features = _from_f64_buffer(payloads["l2_features.f64"])
            if len(model._l1_features) != len(coefficients) or len(model._l2_features) != len(
                coefficients
            ):
                raise PersistenceError("saved penalty vector shape mismatch")
            model.selected_l1_ = {
                int(order): float(rate) for order, rate in state["selected_l1"].items()
            }
            model.selected_l2_ = {
                int(order): float(rate) for order, rate in state["selected_l2"].items()
            }
            model.selected_rates_ = {
                "l1": dict(model.selected_l1_),
                "l2": dict(model.selected_l2_),
            }
            model.convergence_report_ = dict(state["convergence_report"])
            model.alo_report_ = state["alo_report"]
            model.timings_ = dict(state["timings"])
            model.dimensions_ = dict(state["dimensions"])
            model.metadata_ = dict(state["metadata"])
            model.metadata_.update(
                {
                    "serialized_backend": str(state["backend"]),
                    "serialized_device": state["device"],
                    "serialized_precision": str(state["precision"]),
                    "backend": selected_backend,
                    "device": runtime_device,
                    "precision": precision,
                    "auto_fallback_reason": fallback_reason,
                }
            )
            model.backend_ = selected_backend
            model.device_ = runtime_device
            model.precision_ = precision
            model.reference_levels_ = dict(state["reference_levels"])
            model.schema_ = schema
            model._design_hash = schema.design_hash
            model._training_data = None
            model._refresh_summary_attributes()
            return model
        except PersistenceError:
            raise
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise PersistenceError(f"invalid model archive payload: {error}") from error


__all__ = ["PPMLElasticNet", "available_devices"]
