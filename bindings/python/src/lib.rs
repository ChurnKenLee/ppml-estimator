use std::path::PathBuf;
use std::sync::Arc;

use ppml_estimator::{
    AloConfig, CheckpointOptions, FistaConfig, FistaReport, HessianMode, MetaReport, Precision,
    PreparedData as CorePreparedData, available_devices as core_available_devices,
    diagnostics_wgpu, evaluate_alo as core_evaluate_alo, forward, forward_wgpu,
    hessian_vector_product, objective, preflight_device as core_preflight_device,
    smooth_value_and_gradient, solve_fista,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyModule};
use serde_json::json;

fn runtime_error(error: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(format!("{error:#}"))
}

fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(format!("{error:#}"))
}

fn decode_f64(value: &Bound<'_, PyBytes>, name: &str) -> PyResult<Vec<f64>> {
    let bytes = value.as_bytes();
    if !bytes.len().is_multiple_of(8) {
        return Err(value_error(format!(
            "{name} byte buffer has length {}, which is not divisible by eight",
            bytes.len()
        )));
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|chunk| f64::from_le_bytes(chunk.try_into().expect("eight-byte chunk")))
        .collect())
}

fn decode_u64(value: &Bound<'_, PyBytes>, name: &str) -> PyResult<Vec<usize>> {
    let bytes = value.as_bytes();
    if !bytes.len().is_multiple_of(8) {
        return Err(value_error(format!(
            "{name} byte buffer has length {}, which is not divisible by eight",
            bytes.len()
        )));
    }
    bytes
        .chunks_exact(8)
        .map(|chunk| {
            let value = u64::from_le_bytes(chunk.try_into().expect("eight-byte chunk"));
            usize::try_from(value)
                .map_err(|_| value_error(format!("{name} contains an index too large for usize")))
        })
        .collect()
}

fn encode_f64<'py>(py: Python<'py>, values: &[f64]) -> Bound<'py, PyBytes> {
    let mut bytes = Vec::with_capacity(values.len() * 8);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    PyBytes::new(py, &bytes)
}

fn parse_precision(value: &str) -> PyResult<Precision> {
    match value {
        "f64" => Ok(Precision::F64),
        "f32" => Ok(Precision::F32),
        _ => Err(value_error("precision must be 'f64' or 'f32'")),
    }
}

#[pyclass(name = "PreparedData", module = "ppml_estimator._core", frozen)]
struct PyPreparedData {
    inner: Arc<CorePreparedData>,
}

#[pymethods]
impl PyPreparedData {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        num_groups,
        num_components,
        num_signatures,
        num_group_signature_pairs,
        num_component_signature_pairs,
        group_offsets,
        component_indices,
        exposure,
        outcomes,
        weights,
        offsets,
        row_offsets,
        feature_indices,
        feature_values,
        feature_orders,
        parent_offsets,
        parents,
        predictor_clip=15.0
    ))]
    fn new(
        num_groups: usize,
        num_components: usize,
        num_signatures: usize,
        num_group_signature_pairs: usize,
        num_component_signature_pairs: usize,
        group_offsets: &Bound<'_, PyBytes>,
        component_indices: &Bound<'_, PyBytes>,
        exposure: &Bound<'_, PyBytes>,
        outcomes: &Bound<'_, PyBytes>,
        weights: &Bound<'_, PyBytes>,
        offsets: &Bound<'_, PyBytes>,
        row_offsets: &Bound<'_, PyBytes>,
        feature_indices: &Bound<'_, PyBytes>,
        feature_values: &Bound<'_, PyBytes>,
        feature_orders: &Bound<'_, PyBytes>,
        parent_offsets: &Bound<'_, PyBytes>,
        parents: &Bound<'_, PyBytes>,
        predictor_clip: f64,
    ) -> PyResult<Self> {
        let inner = CorePreparedData::new(
            num_groups,
            num_components,
            num_signatures,
            num_group_signature_pairs,
            num_component_signature_pairs,
            decode_u64(group_offsets, "group_offsets")?,
            decode_u64(component_indices, "component_indices")?,
            decode_f64(exposure, "exposure")?,
            decode_f64(outcomes, "outcomes")?,
            decode_f64(weights, "weights")?,
            decode_f64(offsets, "offsets")?,
            decode_u64(row_offsets, "row_offsets")?,
            decode_u64(feature_indices, "feature_indices")?,
            decode_f64(feature_values, "feature_values")?,
            feature_orders
                .as_bytes()
                .iter()
                .map(|value| *value as i8)
                .collect(),
            decode_u64(parent_offsets, "parent_offsets")?,
            decode_u64(parents, "parents")?,
            predictor_clip,
        )
        .map_err(value_error)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    #[getter]
    fn fingerprint(&self) -> String {
        self.inner.fingerprint()
    }

    #[getter]
    fn dimensions_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.dimensions()).map_err(runtime_error)
    }

    fn __repr__(&self) -> String {
        let dimensions = self.inner.dimensions();
        format!(
            "PreparedData(groups={}, components={}, memberships={}, features={})",
            dimensions.groups, dimensions.components, dimensions.memberships, dimensions.features
        )
    }
}

#[pyclass(name = "NativeFit", module = "ppml_estimator._core", frozen)]
struct PyNativeFit {
    report: FistaReport,
}

#[pymethods]
impl PyNativeFit {
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        encode_f64(py, &self.report.coefficients)
    }

    #[getter]
    fn predictions<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        encode_f64(py, &self.report.predictions)
    }

    #[getter]
    fn membership_predictions<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        encode_f64(py, &self.report.membership_predictions)
    }

    #[getter]
    fn objective_history<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        encode_f64(py, &self.report.objective_history)
    }

    #[getter]
    fn report_json(&self) -> PyResult<String> {
        serde_json::to_string(&json!({
            "iterations": self.report.iterations,
            "max_parameter_change": self.report.max_parameter_change,
            "final_lipschitz": self.report.final_lipschitz,
            "objective": self.report.objective,
            "converged": self.report.converged,
            "resumed": self.report.resumed,
        }))
        .map_err(runtime_error)
    }
}

#[pyclass(name = "NativePrediction", module = "ppml_estimator._core", frozen)]
struct PyNativePrediction {
    groups: Vec<f64>,
    memberships: Vec<f64>,
}

#[pymethods]
impl PyNativePrediction {
    #[getter]
    fn groups<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        encode_f64(py, &self.groups)
    }

    #[getter]
    fn memberships<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        encode_f64(py, &self.memberships)
    }
}

#[pyclass(name = "NativeMeta", module = "ppml_estimator._core", frozen)]
struct PyNativeMeta {
    report: MetaReport,
}

#[pymethods]
impl PyNativeMeta {
    #[getter]
    fn report_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.report).map_err(runtime_error)
    }
}

#[pyclass(name = "NativeDiagnostics", module = "ppml_estimator._core", frozen)]
struct PyNativeDiagnostics {
    objective: f64,
    gradient: Vec<f64>,
    hvp: Vec<f64>,
}

#[pymethods]
impl PyNativeDiagnostics {
    #[getter]
    fn objective(&self) -> f64 {
        self.objective
    }

    #[getter]
    fn gradient<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        encode_f64(py, &self.gradient)
    }

    #[getter]
    fn hvp<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        encode_f64(py, &self.hvp)
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    data,
    l1,
    l2,
    config_json,
    initial=None,
    checkpoint_path=None,
    checkpoint_every=0,
    resume=false
))]
fn fit(
    py: Python<'_>,
    data: &PyPreparedData,
    l1: &Bound<'_, PyBytes>,
    l2: &Bound<'_, PyBytes>,
    config_json: &str,
    initial: Option<&Bound<'_, PyBytes>>,
    checkpoint_path: Option<PathBuf>,
    checkpoint_every: usize,
    resume: bool,
) -> PyResult<PyNativeFit> {
    let l1 = decode_f64(l1, "l1")?;
    let l2 = decode_f64(l2, "l2")?;
    let initial = initial
        .map(|value| decode_f64(value, "initial"))
        .transpose()?;
    let config: FistaConfig = serde_json::from_str(config_json).map_err(value_error)?;
    let data = Arc::clone(&data.inner);
    let result = py.detach(|| {
        solve_fista(
            &data,
            &l1,
            &l2,
            &config,
            initial.as_deref(),
            &CheckpointOptions {
                path: checkpoint_path,
                every: checkpoint_every,
                resume,
            },
        )
    });
    result
        .map(|report| PyNativeFit { report })
        .map_err(runtime_error)
}

#[pyfunction]
#[pyo3(signature = (data, coefficients, precision, device_selector=None))]
fn predict(
    py: Python<'_>,
    data: &PyPreparedData,
    coefficients: &Bound<'_, PyBytes>,
    precision: &str,
    device_selector: Option<&str>,
) -> PyResult<PyNativePrediction> {
    let coefficients = decode_f64(coefficients, "coefficients")?;
    let precision = parse_precision(precision)?;
    let data = Arc::clone(&data.inner);
    let state = py
        .detach(|| {
            if let Some(selector) = device_selector {
                if precision != Precision::F32 {
                    anyhow::bail!("the WGPU prediction backend requires f32 precision");
                }
                forward_wgpu(&data, &coefficients, Some(selector))
            } else {
                forward(&data, &coefficients, precision)
            }
        })
        .map_err(runtime_error)?;
    Ok(PyNativePrediction {
        groups: state.groups,
        memberships: state.memberships,
    })
}

#[pyfunction]
fn evaluate_alo(
    py: Python<'_>,
    data: &PyPreparedData,
    coefficients: &Bound<'_, PyBytes>,
    l2: &Bound<'_, PyBytes>,
    precision: &str,
    config_json: &str,
) -> PyResult<PyNativeMeta> {
    let coefficients = decode_f64(coefficients, "coefficients")?;
    let l2 = decode_f64(l2, "l2")?;
    let precision = parse_precision(precision)?;
    let config: AloConfig = serde_json::from_str(config_json).map_err(value_error)?;
    let data = Arc::clone(&data.inner);
    let report = py
        .detach(|| core_evaluate_alo(&data, &coefficients, &l2, precision, &config))
        .map_err(runtime_error)?;
    Ok(PyNativeMeta { report })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    data,
    coefficients,
    l1,
    l2,
    vector,
    precision,
    hessian,
    device_selector=None
))]
fn diagnostics(
    py: Python<'_>,
    data: &PyPreparedData,
    coefficients: &Bound<'_, PyBytes>,
    l1: &Bound<'_, PyBytes>,
    l2: &Bound<'_, PyBytes>,
    vector: &Bound<'_, PyBytes>,
    precision: &str,
    hessian: &str,
    device_selector: Option<&str>,
) -> PyResult<PyNativeDiagnostics> {
    let coefficients = decode_f64(coefficients, "coefficients")?;
    let l1 = decode_f64(l1, "l1")?;
    let l2 = decode_f64(l2, "l2")?;
    let vector = decode_f64(vector, "vector")?;
    let precision = parse_precision(precision)?;
    let hessian = match hessian {
        "fisher" => HessianMode::Fisher,
        "observed" => HessianMode::Observed,
        _ => return Err(value_error("hessian must be 'fisher' or 'observed'")),
    };
    let data = Arc::clone(&data.inner);
    let result = py.detach(|| {
        if let Some(selector) = device_selector {
            ensure_f32_diagnostics(precision)?;
            return diagnostics_wgpu(
                &data,
                &coefficients,
                &l1,
                &l2,
                &vector,
                hessian,
                Some(selector),
            );
        }
        let objective = objective(&data, &coefficients, &l1, &l2, precision)?;
        let (_, gradient, state) = smooth_value_and_gradient(&data, &coefficients, &l2, precision)?;
        let hvp = hessian_vector_product(&data, &state, &l2, &vector, precision, hessian);
        anyhow::Ok((objective, gradient, hvp))
    });
    let (objective, gradient, hvp) = result.map_err(runtime_error)?;
    Ok(PyNativeDiagnostics {
        objective,
        gradient,
        hvp,
    })
}

fn ensure_f32_diagnostics(precision: Precision) -> anyhow::Result<()> {
    anyhow::ensure!(
        precision == Precision::F32,
        "the WGPU diagnostics backend requires f32 precision"
    );
    Ok(())
}

#[pyfunction]
fn available_devices() -> PyResult<String> {
    serde_json::to_string(&core_available_devices()).map_err(runtime_error)
}

#[pyfunction]
#[pyo3(signature = (selector=None, hardware_only=false))]
fn preflight_device(selector: Option<&str>, hardware_only: bool) -> PyResult<String> {
    let info = core_preflight_device(selector, hardware_only).map_err(runtime_error)?;
    serde_json::to_string(&info).map_err(runtime_error)
}

#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPreparedData>()?;
    module.add_class::<PyNativeFit>()?;
    module.add_class::<PyNativePrediction>()?;
    module.add_class::<PyNativeMeta>()?;
    module.add_class::<PyNativeDiagnostics>()?;
    module.add_function(wrap_pyfunction!(fit, module)?)?;
    module.add_function(wrap_pyfunction!(predict, module)?)?;
    module.add_function(wrap_pyfunction!(evaluate_alo, module)?)?;
    module.add_function(wrap_pyfunction!(diagnostics, module)?)?;
    module.add_function(wrap_pyfunction!(available_devices, module)?)?;
    module.add_function(wrap_pyfunction!(preflight_device, module)?)?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
