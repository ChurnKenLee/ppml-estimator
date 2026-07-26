use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

use h2a_ppml::{
    BilevelConfig, BilevelSession as CoreSession, ParameterLayout,
    PreparedData as CorePreparedData, prepare_from_parquet, synthetic_data,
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

#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPreparedData>()?;
    module.add_class::<PyBilevelSession>()?;
    module.add_function(wrap_pyfunction!(prepare, module)?)?;
    module.add_function(wrap_pyfunction!(synthetic, module)?)?;
    module.add_function(wrap_pyfunction!(default_config_json, module)?)?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
