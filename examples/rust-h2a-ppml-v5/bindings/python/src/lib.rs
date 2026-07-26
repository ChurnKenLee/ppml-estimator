use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

use h2a_ppml::{
    AdmmConfig, BayesianGlmRequest, BilevelConfig, BilevelSession as CoreSession,
    ElasticNetPenalty, EtwfeConfig, EtwfePenaltyConfig, EtwfeRequest, GlmFistaConfig,
    Model, MultinomialData, MundlakConfig, PanelInput, ParameterLayout,
    PreparedData as CorePreparedData, SolverMethod, VcovConfig, append_mundlak, fit_bayesian_glm,
    fit_etwfe, prepare_from_parquet, solve_admm, solve_multinomial_fista, synthetic_data,
    write_predictions_parquet,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use serde_json::json;

fn runtime_error(error: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

#[pyclass(name = "PreparedData", module = "h2a_ppml._core")]
struct PyPreparedData {
    inner: Arc<CorePreparedData>,
}

impl PyPreparedData {
    fn from_core(data: CorePreparedData) -> Self {
        Self {
            inner: Arc::new(data),
        }
    }
}

#[pymethods]
impl PyPreparedData {
    #[getter]
    fn fingerprint(&self) -> String {
        self.inner.fingerprint()
    }

    #[getter]
    fn dimensions_json(&self) -> PyResult<String> {
        let layout = ParameterLayout::new(self.inner.as_ref()).map_err(runtime_error)?;
        serde_json::to_string(&self.inner.dimensions(layout.total, 0)).map_err(runtime_error)
    }

    #[getter]
    fn timings_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.timings.snapshot()).map_err(runtime_error)
    }

    fn __repr__(&self) -> String {
        format!(
            "PreparedData(patches={}, signatures={}, soil_cells={}, groups={})",
            self.inner.n_patches(),
            self.inner.n_signatures(),
            self.inner.n_soil_cells(),
            self.inner.num_groups,
        )
    }
}

struct SessionState {
    session: CoreSession,
    finished: bool,
}

#[pyclass(name = "BilevelSession", module = "h2a_ppml._core")]
struct PyBilevelSession {
    state: Mutex<SessionState>,
}

impl PyBilevelSession {
    fn lock(&self) -> Result<MutexGuard<'_, SessionState>, String> {
        self.state
            .lock()
            .map_err(|_| "bilevel session lock was poisoned".to_owned())
    }
}

#[pymethods]
impl PyBilevelSession {
    #[new]
    #[pyo3(signature = (data, checkpoint_path, history_path, config_json=None, reset=false))]
    fn new(
        data: &PyPreparedData,
        checkpoint_path: PathBuf,
        history_path: PathBuf,
        config_json: Option<&str>,
        reset: bool,
    ) -> PyResult<Self> {
        let config = match config_json {
            Some(value) => serde_json::from_str::<BilevelConfig>(value).map_err(value_error)?,
            None => BilevelConfig::default(),
        };
        let session = CoreSession::new_shared(
            Arc::clone(&data.inner),
            checkpoint_path,
            history_path,
            config,
            reset,
        )
        .map_err(runtime_error)?;
        Ok(Self {
            state: Mutex::new(SessionState {
                session,
                finished: false,
            }),
        })
    }

    #[getter]
    fn iteration(&self) -> PyResult<usize> {
        self.lock()
            .map(|state| state.session.iteration())
            .map_err(runtime_error)
    }

    #[getter]
    fn is_complete(&self) -> PyResult<bool> {
        self.lock()
            .map(|state| state.finished || state.session.is_complete())
            .map_err(runtime_error)
    }

    #[pyo3(signature = (steps=1))]
    fn run_steps(&self, py: Python<'_>, steps: usize) -> PyResult<String> {
        if steps == 0 {
            return Ok("[]".to_owned());
        }
        let outcome: Result<String, String> = py.detach(|| {
            let mut state = self.lock()?;
            if state.finished {
                return Err("bilevel session has already been finalized".to_owned());
            }
            let reports = state
                .session
                .run_steps(steps)
                .map_err(|error| error.to_string())?;
            serde_json::to_string(&reports).map_err(|error| error.to_string())
        });
        outcome.map_err(runtime_error)
    }

    #[pyo3(signature = (output_path=None))]
    fn finish(&self, py: Python<'_>, output_path: Option<PathBuf>) -> PyResult<String> {
        let outcome: Result<String, String> = py.detach(|| {
            let mut state = self.lock()?;
            if state.finished {
                return Err("bilevel session has already been finalized".to_owned());
            }
            let result = state.session.finish().map_err(|error| error.to_string())?;
            if let Some(path) = output_path.as_deref() {
                let predictions = result
                    .final_fit
                    .model
                    .predictions(state.session.data())
                    .map_err(|error| error.to_string())?;
                write_predictions_parquet(path, state.session.data(), &predictions)
                    .map_err(|error| error.to_string())?;
            }
            state.finished = true;
            serde_json::to_string(&json!({
                "best_l1": result.best_l1,
                "best_l2": result.best_l2,
                "best_alo": result.best_alo,
                "outer_iterations_completed": result.outer_iterations_completed,
                "dimensions": result.dimensions,
                "timings": result.timings,
                "final_fit": {
                    "iterations": result.final_fit.iterations,
                    "max_parameter_change": result.final_fit.max_parameter_change,
                    "final_lipschitz": result.final_fit.final_lipschitz,
                    "full_objective": result.final_fit.full_objective,
                    "converged": result.final_fit.converged,
                },
                "output_path": output_path,
            }))
            .map_err(|error| error.to_string())
        });
        outcome.map_err(runtime_error)
    }

    fn __repr__(&self) -> PyResult<String> {
        let state = self.lock().map_err(runtime_error)?;
        Ok(format!(
            "BilevelSession(iteration={}, complete={})",
            state.session.iteration(),
            state.finished || state.session.is_complete(),
        ))
    }
}

#[pyfunction]
fn prepare(py: Python<'_>, data_dir: PathBuf) -> PyResult<PyPreparedData> {
    let result = py.detach(|| prepare_from_parquet(&data_dir));
    result.map(PyPreparedData::from_core).map_err(runtime_error)
}

#[pyfunction]
fn synthetic() -> PyPreparedData {
    PyPreparedData::from_core(synthetic_data())
}

#[pyfunction]
fn default_config_json() -> PyResult<String> {
    serde_json::to_string_pretty(&BilevelConfig::default()).map_err(runtime_error)
}

#[pyfunction]
fn default_admm_config_json() -> PyResult<String> {
    serde_json::to_string_pretty(&AdmmConfig::default()).map_err(runtime_error)
}

#[pyfunction]
fn default_etwfe_options_json() -> PyResult<String> {
    serde_json::to_string_pretty(&json!({
        "design": EtwfeConfig::default(),
        "solver_method": SolverMethod::Fista,
        "solver": GlmFistaConfig::default(),
        "admm": AdmmConfig::default(),
        "penalty": EtwfePenaltyConfig::default(),
        "vcov": VcovConfig::default(),
    }))
    .map_err(runtime_error)
}

#[pyfunction]
fn fit_etwfe_json(py: Python<'_>, request_json: &str) -> PyResult<String> {
    let request = serde_json::from_str::<EtwfeRequest>(request_json).map_err(value_error)?;
    let result = py.detach(|| fit_etwfe(&request));
    serde_json::to_string(&result.map_err(runtime_error)?).map_err(runtime_error)
}

#[pyfunction]
#[pyo3(signature = (input_json, config_json=None))]
fn append_mundlak_json(input_json: &str, config_json: Option<&str>) -> PyResult<String> {
    let input = serde_json::from_str::<PanelInput>(input_json).map_err(value_error)?;
    let config = config_json.map_or_else(
        || Ok(MundlakConfig::default()),
        serde_json::from_str::<MundlakConfig>,
    )
    .map_err(value_error)?;
    serde_json::to_string(&append_mundlak(&input, &config).map_err(runtime_error)?)
        .map_err(runtime_error)
}

#[pyfunction]
#[pyo3(signature = (data_json, config_json=None, l1=0.0, l2=0.0, penalize_intercepts=false))]
fn fit_multinomial_json(
    py: Python<'_>,
    data_json: &str,
    config_json: Option<&str>,
    l1: f64,
    l2: f64,
    penalize_intercepts: bool,
) -> PyResult<String> {
    let data = serde_json::from_str::<MultinomialData>(data_json).map_err(value_error)?;
    let config = config_json.map_or_else(
        || Ok(GlmFistaConfig::default()),
        serde_json::from_str::<GlmFistaConfig>,
    )
    .map_err(value_error)?;
    let parameters = data.design.ncols * (data.classes.saturating_sub(1));
    let mut penalty = ElasticNetPenalty::broadcast(parameters, l1, l2, true);
    if !penalize_intercepts && data.design.ncols > 0 {
        for class in 0..data.classes.saturating_sub(1) {
            penalty.l1[class * data.design.ncols] = 0.0;
            penalty.l2[class * data.design.ncols] = 0.0;
        }
    }
    let result = py.detach(|| solve_multinomial_fista(&data, &penalty, &config, None));
    serde_json::to_string(&result.map_err(runtime_error)?).map_err(runtime_error)
}

#[pyfunction]
fn fit_bayesian_glm_json(py: Python<'_>, request_json: &str) -> PyResult<String> {
    let request = serde_json::from_str::<BayesianGlmRequest>(request_json).map_err(value_error)?;
    let result = py.detach(|| fit_bayesian_glm(&request));
    serde_json::to_string(&result.map_err(runtime_error)?).map_err(runtime_error)
}

#[pyfunction]
#[pyo3(signature = (data, l1_rates, l2_rates, config_json=None, output_path=None, include_parameters=false))]
fn fit_admm_json(
    py: Python<'_>,
    data: &PyPreparedData,
    l1_rates: Vec<f64>,
    l2_rates: Vec<f64>,
    config_json: Option<&str>,
    output_path: Option<PathBuf>,
    include_parameters: bool,
) -> PyResult<String> {
    let config = config_json.map_or_else(
        || Ok(AdmmConfig::default()),
        serde_json::from_str::<AdmmConfig>,
    )
    .map_err(value_error)?;
    let data = Arc::clone(&data.inner);
    let outcome: Result<String, String> = py.detach(|| {
        let layout = ParameterLayout::new(&data).map_err(|error| error.to_string())?;
        let initial = Model::zeros(layout);
        let report = solve_admm(
            &initial,
            &data,
            &l1_rates,
            &l2_rates,
            config,
            None,
        )
        .map_err(|error| error.to_string())?;
        if let Some(path) = output_path.as_deref() {
            let predictions = report
                .model
                .predictions(&data)
                .map_err(|error| error.to_string())?;
            write_predictions_parquet(path, &data, &predictions)
                .map_err(|error| error.to_string())?;
        }
        let active_parameters = report
            .model
            .params
            .iter()
            .filter(|value| value.abs() > 1e-8)
            .count();
        serde_json::to_string(&json!({
            "iterations": report.iterations,
            "converged": report.converged,
            "full_objective": report.full_objective,
            "primal_residual_norm": report.primal_residual_norm,
            "dual_residual_norm": report.dual_residual_norm,
            "stationarity_residual_norm": report.stationarity_residual_norm,
            "primal_tolerance": report.primal_tolerance,
            "dual_tolerance": report.dual_tolerance,
            "stationarity_tolerance": report.stationarity_tolerance,
            "rho": report.rho,
            "rho_updates": report.rho_updates,
            "smooth_iterations": report.smooth_iterations,
            "cg_iterations": report.cg_iterations,
            "cg_failures": report.cg_failures,
            "active_parameters": active_parameters,
            "parameter_count": report.model.params.len(),
            "parameters": include_parameters.then_some(report.model.params),
            "output_path": output_path,
        }))
        .map_err(|error| error.to_string())
    });
    outcome.map_err(runtime_error)
}

#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPreparedData>()?;
    module.add_class::<PyBilevelSession>()?;
    module.add_function(wrap_pyfunction!(prepare, module)?)?;
    module.add_function(wrap_pyfunction!(synthetic, module)?)?;
    module.add_function(wrap_pyfunction!(default_config_json, module)?)?;
    module.add_function(wrap_pyfunction!(default_admm_config_json, module)?)?;
    module.add_function(wrap_pyfunction!(default_etwfe_options_json, module)?)?;
    module.add_function(wrap_pyfunction!(fit_etwfe_json, module)?)?;
    module.add_function(wrap_pyfunction!(append_mundlak_json, module)?)?;
    module.add_function(wrap_pyfunction!(fit_multinomial_json, module)?)?;
    module.add_function(wrap_pyfunction!(fit_bayesian_glm_json, module)?)?;
    module.add_function(wrap_pyfunction!(fit_admm_json, module)?)?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
