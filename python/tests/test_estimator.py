from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import ppml_estimator._estimator as estimator_module
import pytest
from ppml_estimator import (
    BackendError,
    FactorizedDataset,
    PersistenceError,
    PPMLElasticNet,
    available_devices,
)


def numerical_dataset(*, predictor_clip: float = 15.0) -> FactorizedDataset:
    return FactorizedDataset.from_frames(
        {
            "g": ["a", "b", "c"],
            "y": [3.0, 2.0, 5.0],
            "w": [1.0, 2.0, 0.5],
            "o": [0.1, -0.05, 0.2],
            "gx": [1.0, 2.0, 5.0],
        },
        {"c": ["u", "v"], "cx": [2.0, 6.0]},
        {
            "g": ["a", "a", "b", "c", "c"],
            "c": ["u", "v", "u", "u", "v"],
            "e": [1.0, 0.4, 1.2, 0.5, 0.8],
        },
        formula="1 + gx + cx",
        group_key="g",
        component_key="c",
        outcome="y",
        exposure="e",
        weight="w",
        offset="o",
        predictor_clip=predictor_clip,
    )


def fit_cpu(dataset: FactorizedDataset, **kwargs: Any) -> PPMLElasticNet:
    return PPMLElasticNet(
        l1=0.002,
        l2=0.003,
        backend="cpu",
        max_iter=300,
        tol=1e-8,
        **kwargs,
    ).fit(dataset)


def materialized_state(
    dataset: FactorizedDataset,
    coefficients: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    schema = dataset.schema
    gx = schema.factor_map["gx"]
    cx = schema.factor_map["cx"]
    assert gx.mean is not None and gx.scale is not None
    assert cx.mean is not None and cx.scale is not None
    group_gx = (np.asarray([1.0, 2.0, 5.0]) - gx.mean) / gx.scale
    component_cx = (np.asarray([2.0, 6.0]) - cx.mean) / cx.scale
    group = np.asarray([0, 0, 1, 2, 2], dtype=np.int64)
    component = np.asarray([0, 1, 0, 0, 1], dtype=np.int64)
    exposure = np.asarray([1.0, 0.4, 1.2, 0.5, 0.8])
    offsets = np.asarray([0.1, -0.05, 0.2])
    design = np.column_stack([np.ones(len(group)), group_gx[group], component_cx[component]])
    eta = np.minimum(offsets[group] + design @ coefficients, schema.predictor_clip)
    workers = exposure * np.exp(eta)
    mu = np.bincount(group, weights=workers, minlength=3)
    return design, group, workers, mu, eta


def test_factorized_predictions_objective_gradient_and_hvps_match_materialized_reference() -> None:
    dataset = numerical_dataset()
    model = fit_cpu(dataset)
    design, group, workers, mu, _ = materialized_state(dataset, model.coef_)
    np.testing.assert_allclose(model.training_predictions_, mu, rtol=1e-12, atol=1e-12)

    y = np.asarray([3.0, 2.0, 5.0])
    weights = np.asarray([1.0, 2.0, 0.5])
    weight_sum = weights.sum()
    manual_objective = (
        np.sum(weights * (mu - y * np.log(mu + 1e-7))) / weight_sum
        + np.sum(model._l1_features * np.abs(model.coef_))
        + np.sum(model._l2_features * model.coef_**2)
    )
    direction = np.asarray([0.2, -0.3, 0.4])
    observed = model._diagnostics(dataset, direction, hessian="observed")
    assert observed["objective"] == pytest.approx(manual_objective, rel=1e-12, abs=1e-12)

    residual = weights[group] / weight_sum * (1.0 - y[group] / (mu[group] + 1e-7))
    manual_gradient = design.T @ (residual * workers) + 2.0 * model._l2_features * model.coef_
    np.testing.assert_allclose(observed["gradient"], manual_gradient, rtol=2e-11, atol=2e-11)

    fisher = np.zeros((3, 3))
    observed_hessian = np.zeros((3, 3))
    for group_index in range(3):
        rows = group == group_index
        aggregate = design[rows].T @ workers[rows]
        fisher += (
            weights[group_index]
            / weight_sum
            * np.outer(aggregate, aggregate)
            / (mu[group_index] + 1e-7)
        )
        first = 1.0 - y[group_index] / (mu[group_index] + 1e-7)
        second = design[rows].T @ (workers[rows, None] * design[rows]) * first + y[group_index] / (
            mu[group_index] + 1e-7
        ) ** 2 * np.outer(aggregate, aggregate)
        observed_hessian += weights[group_index] / weight_sum * second
    ridge = np.diag(2.0 * model._l2_features)
    np.testing.assert_allclose(
        model._diagnostics(dataset, direction, hessian="fisher")["hvp"],
        (fisher + ridge) @ direction,
        rtol=2e-11,
        atol=2e-11,
    )
    np.testing.assert_allclose(
        observed["hvp"],
        (observed_hessian + ridge) @ direction,
        rtol=2e-10,
        atol=2e-10,
    )


def test_fixed_fit_has_monotone_history_and_warm_start() -> None:
    dataset = numerical_dataset()
    model = PPMLElasticNet(
        0.01,
        0.005,
        backend="cpu",
        max_iter=80,
        tol=1e-7,
        warm_start=True,
    ).fit(dataset)
    history = np.asarray(model.convergence_report_["objective_history"])
    assert np.all(np.diff(history) <= 1e-10)
    first_iterations = model.convergence_report_["iterations"]
    model.fit(dataset)
    assert model.convergence_report_["iterations"] <= first_iterations


def test_order_mapping_contract_and_intercept_is_unpenalized() -> None:
    dataset = FactorizedDataset.from_arrays(
        ["a", "b", "c"],
        ["u", "v"],
        ["a", "a", "b", "c", "c"],
        ["u", "v", "u", "u", "v"],
        [3.0, 2.0, 5.0],
        [1.0, 0.4, 1.2, 0.5, 0.8],
        formula="1 + x + C(k)",
        group_predictors={"x": [1.0, 2.0, 5.0]},
        component_predictors={"k": ["A", "B"]},
    )
    with pytest.raises(ValueError, match="cover every present order"):
        PPMLElasticNet({0: 0.1}, {0: 0.1, 1: 0.1}, backend="cpu").fit(dataset)
    model = PPMLElasticNet(
        {0: 100.0, 1: 100.0},
        {0: 100.0, 1: 100.0},
        backend="cpu",
    ).fit(dataset)
    intercept = list(model.feature_names_).index("Intercept")
    assert model._l1_features[intercept] == 0.0
    assert model._l2_features[intercept] == 0.0
    assert model.coef_[intercept] != 0.0


def test_alo_tunes_l1_and_l2_independently_and_reports_krylov_state() -> None:
    dataset = numerical_dataset()
    model = PPMLElasticNet(
        0.01,
        0.005,
        tuning="alo",
        backend="cpu",
        max_iter=120,
        alo_max_iter=2,
        alo_hutchinson_samples=2,
    ).fit(dataset)
    assert model.alo_report_ is not None
    assert model.alo_report_["iterations"] >= 1
    assert model.alo_report_["final_meta"]["krylov_method"] == "pcg"
    assert model.selected_l1_[0] > 0.0
    assert model.selected_l2_[0] > 0.0
    assert model.selected_l1_[0] != pytest.approx(0.01, abs=1e-12) or model.selected_l2_[
        0
    ] != pytest.approx(0.005, abs=1e-12)
    with pytest.raises(ValueError, match="strictly positive"):
        PPMLElasticNet(0.0, 0.01, tuning="alo", backend="cpu").fit(dataset)


def test_observed_hessian_selects_cpu_and_rejects_explicit_gpu() -> None:
    dataset = numerical_dataset()
    model = PPMLElasticNet(
        0.01,
        0.01,
        backend="auto",
        hessian="observed",
        max_iter=50,
    ).fit(dataset)
    assert model.backend_ == "cpu"
    assert model.precision_ == "f64"
    with pytest.raises(ValueError, match="observed Hessian"):
        PPMLElasticNet(0.01, 0.01, backend="gpu", hessian="observed")


def test_auto_falls_back_only_at_initialization_and_explicit_gpu_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = numerical_dataset()

    def unavailable(_selector: object, _hardware_only: bool) -> str:
        raise RuntimeError("no adapter fixture")

    monkeypatch.setattr(estimator_module._core, "preflight_device", unavailable)
    model = PPMLElasticNet(0.01, 0.01, backend="auto", max_iter=30).fit(dataset)
    assert model.backend_ == "cpu"
    assert "no adapter fixture" in model.metadata_["auto_fallback_reason"]
    with pytest.raises(BackendError, match="requested WGPU"):
        PPMLElasticNet(0.01, 0.01, backend="gpu").fit(dataset)


@pytest.mark.skipif(not available_devices(), reason="no WGPU adapter available")
def test_gpu_f32_matches_cpu_with_documented_tolerances() -> None:
    dataset = numerical_dataset()
    cpu = fit_cpu(dataset)
    device = available_devices()[0]
    gpu = PPMLElasticNet(
        0.002,
        0.003,
        backend="gpu",
        device=device["index"],
        max_iter=300,
        tol=1e-7,
    ).fit(dataset)
    fitted_gpu_coefficients = gpu.coef_.copy()
    gpu.coef_ = cpu.coef_.copy()
    np.testing.assert_allclose(
        gpu.predict(dataset),
        cpu.predict(dataset),
        rtol=2e-4,
        atol=2e-4,
    )
    direction = np.asarray([0.2, -0.3, 0.4])
    gpu_diagnostics = gpu._diagnostics(dataset, direction, hessian="fisher")
    cpu_diagnostics = cpu._diagnostics(dataset, direction, hessian="fisher")
    assert gpu_diagnostics["objective"] == pytest.approx(
        cpu_diagnostics["objective"],
        abs=2e-4,
    )
    np.testing.assert_allclose(
        gpu_diagnostics["gradient"],
        cpu_diagnostics["gradient"],
        rtol=5e-4,
        atol=5e-4,
    )
    np.testing.assert_allclose(
        gpu_diagnostics["hvp"],
        cpu_diagnostics["hvp"],
        rtol=5e-4,
        atol=5e-4,
    )
    gpu.coef_ = fitted_gpu_coefficients
    np.testing.assert_allclose(
        gpu.training_predictions_,
        cpu.training_predictions_,
        rtol=2e-3,
        atol=2e-3,
    )
    assert gpu.convergence_report_["objective"] == pytest.approx(
        cpu.convergence_report_["objective"], abs=2e-3
    )


@pytest.mark.skipif(not available_devices(), reason="no WGPU adapter available")
def test_gpu_alo_uses_f32_fits_and_reports_fisher_pcg() -> None:
    model = PPMLElasticNet(
        0.01,
        0.005,
        tuning="alo",
        backend="gpu",
        device=available_devices()[0]["index"],
        max_iter=80,
        alo_max_iter=1,
        alo_hutchinson_samples=2,
    ).fit(numerical_dataset())
    assert model.backend_ == "gpu"
    assert model.precision_ == "f32"
    assert model.alo_report_ is not None
    assert model.alo_report_["iterations"] == 1
    assert model.alo_report_["final_meta"]["krylov_method"] == "pcg"


def test_prediction_from_frames_and_membership_contributions() -> None:
    dataset = numerical_dataset()
    model = fit_cpu(dataset)
    groups = {
        "g": ["a", "b", "c"],
        "o": [0.1, -0.05, 0.2],
        "gx": [1.0, 2.0, 5.0],
    }
    components = {"c": ["u", "v"], "cx": [2.0, 6.0]}
    memberships = {
        "g": ["a", "a", "b", "c", "c"],
        "c": ["u", "v", "u", "u", "v"],
        "e": [1.0, 0.4, 1.2, 0.5, 0.8],
    }
    group_predictions = model.predict(
        groups=groups,
        components=components,
        memberships=memberships,
    )
    membership_predictions = model.predict_memberships(
        groups=groups,
        components=components,
        memberships=memberships,
    )
    np.testing.assert_allclose(group_predictions, model.training_predictions_)
    np.testing.assert_allclose(
        group_predictions,
        [
            membership_predictions[:2].sum(),
            membership_predictions[2],
            membership_predictions[3:].sum(),
        ],
    )


def test_checkpoint_resume_and_model_archive_round_trip(tmp_path: Path) -> None:
    dataset = numerical_dataset()
    checkpoint = tmp_path / "fit.checkpoint"
    first = PPMLElasticNet(
        0.01,
        0.01,
        backend="cpu",
        max_iter=10,
        checkpoint_path=checkpoint,
        checkpoint_every=2,
    ).fit(dataset)
    assert checkpoint.exists()
    resumed = PPMLElasticNet(
        0.01,
        0.01,
        backend="cpu",
        max_iter=80,
        checkpoint_path=checkpoint,
        checkpoint_every=2,
        resume=True,
    ).fit(dataset)
    assert resumed.convergence_report_["resumed"]
    assert resumed.convergence_report_["iterations"] > first.convergence_report_["iterations"]

    archive = tmp_path / "model.ppml"
    resumed.save(archive)
    restored = PPMLElasticNet.load(archive, backend="cpu")
    np.testing.assert_array_equal(restored.coef_, resumed.coef_)
    np.testing.assert_array_equal(restored.training_predictions_, resumed.training_predictions_)
    np.testing.assert_allclose(restored.predict(dataset), resumed.predict(dataset))
    assert restored.schema_.to_dict() == resumed.schema_.to_dict()
    assert restored.selected_rates_ == resumed.selected_rates_


def test_checkpoint_resume_at_iteration_ceiling_has_finite_report(tmp_path: Path) -> None:
    dataset = numerical_dataset()
    checkpoint = tmp_path / "complete.checkpoint"
    first = PPMLElasticNet(
        0.01,
        0.01,
        backend="cpu",
        max_iter=3,
        tol=1e-15,
        checkpoint_path=checkpoint,
    ).fit(dataset)
    resumed = PPMLElasticNet(
        0.01,
        0.01,
        backend="cpu",
        max_iter=3,
        tol=1e-15,
        checkpoint_path=checkpoint,
        resume=True,
    ).fit(dataset)
    assert resumed.convergence_report_["resumed"]
    assert resumed.n_iter_ == first.n_iter_
    assert resumed.convergence_report_["max_parameter_change"] == 0.0
    assert math.isfinite(resumed.objective_)


def test_corrupt_archive_is_rejected(tmp_path: Path) -> None:
    dataset = numerical_dataset()
    model = fit_cpu(dataset)
    archive = tmp_path / "model.ppml"
    model.save(archive)
    corrupt = tmp_path / "corrupt.ppml"
    with zipfile.ZipFile(archive) as source, zipfile.ZipFile(corrupt, "w") as target:
        for name in source.namelist():
            value = source.read(name)
            if name == "coefficients.f64":
                value = bytes([value[0] ^ 1]) + value[1:]
            target.writestr(zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0)), value)
    with pytest.raises(PersistenceError, match="checksum"):
        PPMLElasticNet.load(corrupt)


def test_incompatible_archive_version_is_rejected_and_saves_are_reproducible(
    tmp_path: Path,
) -> None:
    model = fit_cpu(numerical_dataset())
    first = tmp_path / "first.ppml"
    second = tmp_path / "second.ppml"
    model.save(first)
    model.save(second)
    assert first.read_bytes() == second.read_bytes()

    incompatible = tmp_path / "incompatible.ppml"
    with zipfile.ZipFile(first) as source, zipfile.ZipFile(incompatible, "w") as target:
        for name in source.namelist():
            value = source.read(name)
            if name == "manifest.json":
                manifest = json.loads(value)
                manifest["format_version"] = 999
                value = json.dumps(manifest).encode()
            target.writestr(zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0)), value)
    with pytest.raises(PersistenceError, match="unsupported"):
        PPMLElasticNet.load(incompatible)


def test_checkpoint_rejects_different_data(tmp_path: Path) -> None:
    checkpoint = tmp_path / "fit.checkpoint"
    dataset = numerical_dataset()
    PPMLElasticNet(
        0.01,
        0.01,
        backend="cpu",
        max_iter=5,
        checkpoint_path=checkpoint,
    ).fit(dataset)
    changed = FactorizedDataset.from_frames(
        {
            "g": ["a", "b", "c"],
            "y": [4.0, 2.0, 5.0],
            "w": [1.0, 2.0, 0.5],
            "o": [0.1, -0.05, 0.2],
            "gx": [1.0, 2.0, 5.0],
        },
        {"c": ["u", "v"], "cx": [2.0, 6.0]},
        {
            "g": ["a", "a", "b", "c", "c"],
            "c": ["u", "v", "u", "u", "v"],
            "e": [1.0, 0.4, 1.2, 0.5, 0.8],
        },
        formula="1 + gx + cx",
        group_key="g",
        component_key="c",
        outcome="y",
        exposure="e",
        weight="w",
        offset="o",
    )
    with pytest.raises(RuntimeError, match="different prepared data"):
        PPMLElasticNet(
            0.01,
            0.01,
            backend="cpu",
            max_iter=20,
            checkpoint_path=checkpoint,
            resume=True,
        ).fit(changed)


def test_checkpoint_rejects_changed_penalties(tmp_path: Path) -> None:
    checkpoint = tmp_path / "fit.checkpoint"
    dataset = numerical_dataset()
    PPMLElasticNet(
        0.01,
        0.01,
        backend="cpu",
        max_iter=5,
        checkpoint_path=checkpoint,
    ).fit(dataset)
    with pytest.raises(RuntimeError, match="penalty or heredity"):
        PPMLElasticNet(
            0.02,
            0.01,
            backend="cpu",
            max_iter=20,
            checkpoint_path=checkpoint,
            resume=True,
        ).fit(dataset)


def test_corrupt_checkpoint_is_rejected(tmp_path: Path) -> None:
    checkpoint = tmp_path / "fit.checkpoint"
    dataset = numerical_dataset()
    PPMLElasticNet(
        0.01,
        0.01,
        backend="cpu",
        max_iter=5,
        checkpoint_path=checkpoint,
    ).fit(dataset)
    value = bytearray(checkpoint.read_bytes())
    value[len(value) // 2] ^= 1
    checkpoint.write_bytes(value)
    with pytest.raises(RuntimeError, match="checkpoint"):
        PPMLElasticNet(
            0.01,
            0.01,
            backend="cpu",
            max_iter=20,
            checkpoint_path=checkpoint,
            resume=True,
        ).fit(dataset)


@pytest.mark.skipif(not available_devices(), reason="no WGPU adapter available")
def test_gpu_checkpoint_resumes_on_cpu_and_model_load_can_switch_backend(
    tmp_path: Path,
) -> None:
    dataset = numerical_dataset()
    checkpoint = tmp_path / "gpu.checkpoint"
    gpu = PPMLElasticNet(
        0.01,
        0.01,
        backend="gpu",
        device=available_devices()[0]["index"],
        max_iter=5,
        checkpoint_path=checkpoint,
        checkpoint_every=1,
    ).fit(dataset)
    resumed = PPMLElasticNet(
        0.01,
        0.01,
        backend="cpu",
        max_iter=80,
        checkpoint_path=checkpoint,
        resume=True,
    ).fit(dataset)
    assert resumed.backend_ == "cpu"
    assert resumed.convergence_report_["resumed"]

    archive = tmp_path / "gpu-model.ppml"
    gpu.save(archive)
    loaded = PPMLElasticNet.load(archive, backend="cpu")
    assert loaded.backend_ == "cpu"
    assert loaded.precision_ == "f64"
    assert loaded.metadata_["serialized_backend"] == "gpu"
    np.testing.assert_allclose(
        loaded.predict(dataset),
        gpu.predict(dataset),
        rtol=2e-4,
        atol=2e-4,
    )


def test_archive_manifest_is_json_and_contains_no_pickle(tmp_path: Path) -> None:
    model = fit_cpu(numerical_dataset())
    archive = tmp_path / "model.ppml"
    model.save(archive)
    with zipfile.ZipFile(archive) as saved:
        manifest = json.loads(saved.read("manifest.json"))
        assert manifest["format"] == "ppml-estimator-model"
        assert all(not name.endswith((".pkl", ".pickle")) for name in saved.namelist())
        assert set(manifest["members"]) == set(saved.namelist()) - {"manifest.json"}
