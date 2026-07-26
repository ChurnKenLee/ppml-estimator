use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail, ensure};
use blake3::{Hasher, hash};
use serde::{Deserialize, Serialize};

#[cfg(feature = "wgpu")]
use crate::accelerator::GpuEngine;
use crate::data::PreparedData;
use crate::math::{
    objective, objective_from_state, smooth_objective_from_state, smooth_value_and_gradient,
    validate_penalties,
};
use crate::model::{Precision, forward};

const MAX_CHECKPOINT_BYTES: u64 = 512 << 20;
static CHECKPOINT_NONCE: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Heredity {
    None,
    Strong,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct FistaConfig {
    pub max_iterations: usize,
    pub tolerance: f64,
    pub initial_lipschitz: f64,
    pub backtracking_growth: f64,
    pub max_backtracking_steps: usize,
    pub heredity: Heredity,
    pub precision: Precision,
    pub gpu_device: Option<String>,
}

impl Default for FistaConfig {
    fn default() -> Self {
        Self {
            max_iterations: 500,
            tolerance: 1e-6,
            initial_lipschitz: 1.0,
            backtracking_growth: 1.5,
            max_backtracking_steps: 40,
            heredity: Heredity::None,
            precision: Precision::F64,
            gpu_device: None,
        }
    }
}

trait SolverBackend {
    fn objective(&self, coefficients: &[f64], l1: &[f64], l2: &[f64]) -> Result<f64>;
    fn smooth_value_and_gradient(
        &self,
        coefficients: &[f64],
        l2: &[f64],
    ) -> Result<(f64, Vec<f64>, crate::model::ForwardState)>;
    fn forward(&self, coefficients: &[f64]) -> Result<crate::model::ForwardState>;
}

struct RayonBackend<'a> {
    data: &'a PreparedData,
    precision: Precision,
}

impl SolverBackend for RayonBackend<'_> {
    fn objective(&self, coefficients: &[f64], l1: &[f64], l2: &[f64]) -> Result<f64> {
        objective(self.data, coefficients, l1, l2, self.precision)
    }

    fn smooth_value_and_gradient(
        &self,
        coefficients: &[f64],
        l2: &[f64],
    ) -> Result<(f64, Vec<f64>, crate::model::ForwardState)> {
        smooth_value_and_gradient(self.data, coefficients, l2, self.precision)
    }

    fn forward(&self, coefficients: &[f64]) -> Result<crate::model::ForwardState> {
        forward(self.data, coefficients, self.precision)
    }
}

#[cfg(feature = "wgpu")]
impl SolverBackend for GpuEngine {
    fn objective(&self, coefficients: &[f64], l1: &[f64], l2: &[f64]) -> Result<f64> {
        GpuEngine::objective(self, coefficients, l1, l2)
    }

    fn smooth_value_and_gradient(
        &self,
        coefficients: &[f64],
        l2: &[f64],
    ) -> Result<(f64, Vec<f64>, crate::model::ForwardState)> {
        GpuEngine::smooth_value_and_gradient(self, coefficients, l2)
    }

    fn forward(&self, coefficients: &[f64]) -> Result<crate::model::ForwardState> {
        GpuEngine::forward(self, coefficients)
    }
}

#[derive(Clone, Debug, Default)]
pub struct CheckpointOptions {
    pub path: Option<PathBuf>,
    pub every: usize,
    pub resume: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FistaReport {
    pub coefficients: Vec<f64>,
    pub predictions: Vec<f64>,
    pub membership_predictions: Vec<f64>,
    pub iterations: usize,
    pub max_parameter_change: f64,
    pub final_lipschitz: f64,
    pub objective: f64,
    pub objective_history: Vec<f64>,
    pub converged: bool,
    pub resumed: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct CheckpointPayload {
    format_version: u32,
    data_fingerprint: String,
    optimization_fingerprint: String,
    feature_count: usize,
    iteration: usize,
    coefficients: Vec<f64>,
    momentum: Vec<f64>,
    momentum_scale: f64,
    lipschitz: f64,
    objective_history: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct CheckpointEnvelope {
    format: String,
    checksum: String,
    payload: String,
}

fn validate_config(config: &FistaConfig) -> Result<()> {
    ensure!(config.max_iterations > 0, "max_iterations must be positive");
    ensure!(
        config.tolerance.is_finite() && config.tolerance > 0.0,
        "tolerance must be finite and positive"
    );
    ensure!(
        config.initial_lipschitz.is_finite() && config.initial_lipschitz > 0.0,
        "initial_lipschitz must be finite and positive"
    );
    ensure!(
        config.backtracking_growth.is_finite() && config.backtracking_growth > 1.0,
        "backtracking_growth must be greater than one"
    );
    ensure!(
        config.max_backtracking_steps > 0,
        "max_backtracking_steps must be positive"
    );
    Ok(())
}

fn initialize(data: &PreparedData) -> Vec<f64> {
    let mut coefficients = vec![0.0; data.features()];
    if let Some(intercept) = data.feature_orders.iter().position(|order| *order == -1) {
        let weighted_outcome = data
            .outcomes
            .iter()
            .zip(&data.weights)
            .map(|(&outcome, &weight)| outcome * weight)
            .sum::<f64>();
        let weighted_baseline = (0..data.num_groups)
            .map(|group| {
                let exposure = data.exposure
                    [data.group_offsets[group]..data.group_offsets[group + 1]]
                    .iter()
                    .sum::<f64>();
                data.weights[group] * exposure * data.offsets[group].min(data.predictor_clip).exp()
            })
            .sum::<f64>();
        coefficients[intercept] = ((weighted_outcome + 1e-8) / (weighted_baseline + 1e-8)).ln();
    }
    coefficients
}

fn optimization_fingerprint(l1: &[f64], l2: &[f64], heredity: Heredity) -> String {
    let mut hasher = Hasher::new();
    hasher.update(b"ppml-estimator-optimization-v1");
    hasher.update(&[match heredity {
        Heredity::None => 0,
        Heredity::Strong => 1,
    }]);
    hasher.update(&(l1.len() as u64).to_le_bytes());
    for &rate in l1 {
        hasher.update(&rate.to_le_bytes());
    }
    hasher.update(&(l2.len() as u64).to_le_bytes());
    for &rate in l2 {
        hasher.update(&rate.to_le_bytes());
    }
    hasher.finalize().to_hex().to_string()
}

fn proximal_step(
    data: &PreparedData,
    point: &[f64],
    gradient: &[f64],
    step: f64,
    l1: &[f64],
    heredity: Heredity,
    precision: Precision,
) -> Vec<f64> {
    let mut result = point
        .iter()
        .zip(gradient)
        .zip(l1)
        .map(|((&coefficient, &derivative), &rate)| {
            let raw = coefficient - step * derivative;
            let threshold = step * rate;
            let value = raw.signum() * (raw.abs() - threshold).max(0.0);
            match precision {
                Precision::F64 => value,
                Precision::F32 => (value as f32) as f64,
            }
        })
        .collect::<Vec<_>>();
    if heredity == Heredity::Strong {
        for feature in 0..data.features() {
            let parents =
                &data.parents[data.parent_offsets[feature]..data.parent_offsets[feature + 1]];
            if parents.iter().any(|&parent| result[parent] == 0.0) {
                result[feature] = 0.0;
            }
        }
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn take_step(
    data: &PreparedData,
    backend: &impl SolverBackend,
    base: &[f64],
    l1: &[f64],
    l2: &[f64],
    mut lipschitz: f64,
    config: &FistaConfig,
    require_objective_below: Option<f64>,
) -> Result<(Vec<f64>, f64, f64)> {
    let (smooth_at_base, gradient, _) = backend.smooth_value_and_gradient(base, l2)?;
    for search in 0..=config.max_backtracking_steps {
        let step = lipschitz.recip();
        let candidate = proximal_step(
            data,
            base,
            &gradient,
            step,
            l1,
            config.heredity,
            config.precision,
        );
        let candidate_state = backend.forward(&candidate)?;
        let candidate_smooth =
            smooth_objective_from_state(data, &candidate, l2, config.precision, &candidate_state);
        let mut linear = 0.0;
        let mut squared = 0.0;
        for feature in 0..data.features() {
            let difference = candidate[feature] - base[feature];
            linear += gradient[feature] * difference;
            squared += difference * difference;
        }
        let upper = smooth_at_base + linear + 0.5 * lipschitz * squared;
        let candidate_objective =
            objective_from_state(data, &candidate, l1, l2, config.precision, &candidate_state)?;
        let comparison_scale = 1.0 + upper.abs().max(candidate_smooth.abs());
        let comparison_tolerance = match config.precision {
            Precision::F64 => 1e-10 * comparison_scale,
            Precision::F32 => 2e-6 * comparison_scale,
        };
        let majorized = candidate_smooth <= upper + comparison_tolerance;
        let monotone = require_objective_below.is_none_or(|previous| {
            let tolerance = match config.precision {
                Precision::F64 => 1e-12 * (1.0 + previous.abs()),
                Precision::F32 => 2e-6 * (1.0 + previous.abs()),
            };
            candidate_objective <= previous + tolerance
        });
        if majorized && monotone {
            return Ok((candidate, lipschitz, candidate_objective));
        }
        if search == config.max_backtracking_steps {
            bail!("FISTA backtracking failed to find a finite monotone step");
        }
        lipschitz *= config.backtracking_growth;
    }
    unreachable!("loop returns or errors")
}

pub fn solve_fista(
    data: &PreparedData,
    l1: &[f64],
    l2: &[f64],
    config: &FistaConfig,
    initial: Option<&[f64]>,
    checkpoint_options: &CheckpointOptions,
) -> Result<FistaReport> {
    data.validate()?;
    validate_penalties(data, l1, l2)?;
    validate_config(config)?;
    if let Some(initial) = initial {
        ensure!(
            initial.len() == data.features()
                && initial.iter().all(|coefficient| coefficient.is_finite()),
            "warm-start coefficient shape or value is invalid"
        );
    }

    if config.gpu_device.is_some() {
        ensure!(
            config.precision == Precision::F32,
            "the WGPU fitting backend requires f32 precision"
        );
        #[cfg(feature = "wgpu")]
        {
            let selector = config
                .gpu_device
                .as_deref()
                .context("WGPU device selector disappeared during initialization")?;
            let backend = GpuEngine::new(data, Some(selector))?;
            return solve_fista_with_backend(
                data,
                l1,
                l2,
                config,
                initial,
                checkpoint_options,
                &backend,
            );
        }
        #[cfg(not(feature = "wgpu"))]
        bail!("ppml-estimator was built without WGPU support");
    }
    let backend = RayonBackend {
        data,
        precision: config.precision,
    };
    solve_fista_with_backend(data, l1, l2, config, initial, checkpoint_options, &backend)
}

fn solve_fista_with_backend(
    data: &PreparedData,
    l1: &[f64],
    l2: &[f64],
    config: &FistaConfig,
    initial: Option<&[f64]>,
    checkpoint_options: &CheckpointOptions,
    backend: &impl SolverBackend,
) -> Result<FistaReport> {
    let fingerprint = data.fingerprint();
    let optimization_fingerprint = optimization_fingerprint(l1, l2, config.heredity);
    let mut resumed = false;
    let mut start_iteration = 0;
    let mut current = initial.map_or_else(|| initialize(data), ToOwned::to_owned);
    let mut momentum = current.clone();
    let mut momentum_scale = 1.0f64;
    let mut lipschitz = config.initial_lipschitz;
    let mut objective_history = vec![backend.objective(&current, l1, l2)?];

    if checkpoint_options.resume
        && let Some(path) = checkpoint_options.path.as_deref()
        && path.exists()
    {
        let payload = load_checkpoint(path)?;
        ensure!(
            payload.data_fingerprint == fingerprint,
            "checkpoint belongs to different prepared data"
        );
        ensure!(
            payload.optimization_fingerprint == optimization_fingerprint,
            "checkpoint penalty or heredity settings do not match this fit"
        );
        ensure!(
            payload.feature_count == data.features()
                && payload.coefficients.len() == data.features()
                && payload.momentum.len() == data.features(),
            "checkpoint feature shape mismatch"
        );
        ensure!(
            payload.coefficients.iter().all(|value| value.is_finite())
                && payload.momentum.iter().all(|value| value.is_finite())
                && payload.lipschitz.is_finite()
                && payload.lipschitz > 0.0
                && payload.momentum_scale.is_finite()
                && payload.momentum_scale >= 1.0
                && payload.objective_history.len() == payload.iteration + 1
                && payload
                    .objective_history
                    .iter()
                    .all(|value| value.is_finite()),
            "checkpoint contains invalid numeric state"
        );
        start_iteration = payload.iteration;
        current = payload.coefficients;
        momentum = payload.momentum;
        momentum_scale = payload.momentum_scale;
        lipschitz = payload.lipschitz;
        objective_history = payload.objective_history;
        resumed = true;
    }

    // If a checkpoint already reached this invocation's iteration ceiling, no
    // optimizer step runs. Report a finite zero change for that no-op resume.
    let mut max_change = if start_iteration >= config.max_iterations {
        0.0
    } else {
        f64::INFINITY
    };
    let mut iterations = start_iteration;
    let mut converged = false;
    for iteration in start_iteration..config.max_iterations {
        let previous = current.clone();
        let previous_objective = *objective_history
            .last()
            .expect("objective history is initialized");
        let accelerated = take_step(
            data,
            backend,
            &momentum,
            l1,
            l2,
            lipschitz,
            config,
            Some(previous_objective),
        );
        let (next, accepted_lipschitz, next_objective, restarted) = match accelerated {
            Ok((next, accepted_lipschitz, next_objective)) => {
                (next, accepted_lipschitz, next_objective, false)
            }
            Err(_) => {
                let fallback = take_step(
                    data,
                    backend,
                    &current,
                    l1,
                    l2,
                    lipschitz,
                    config,
                    Some(previous_objective),
                );
                let (next, accepted_lipschitz, next_objective) = match fallback {
                    Ok(step) => step,
                    Err(error) => {
                        if let Some(path) = checkpoint_options.path.as_deref() {
                            save_checkpoint(
                                path,
                                &CheckpointPayload {
                                    format_version: 1,
                                    data_fingerprint: fingerprint.clone(),
                                    optimization_fingerprint: optimization_fingerprint.clone(),
                                    feature_count: data.features(),
                                    iteration: iterations,
                                    coefficients: current.clone(),
                                    momentum: momentum.clone(),
                                    momentum_scale,
                                    lipschitz,
                                    objective_history: objective_history.clone(),
                                },
                            )
                            .with_context(|| {
                                format!(
                                    "optimizer step failed and emergency checkpoint {} could not be written",
                                    path.display()
                                )
                            })?;
                            return Err(error).with_context(|| {
                                format!(
                                    "optimizer step failed; recoverable checkpoint written to {}",
                                    path.display()
                                )
                            });
                        }
                        return Err(error).context("optimizer step failed");
                    }
                };
                (next, accepted_lipschitz, next_objective, true)
            }
        };

        max_change = next
            .iter()
            .zip(&previous)
            .map(|(&new, &old)| (new - old).abs())
            .fold(0.0f64, f64::max);
        let raw_scale = 0.5 * (1.0 + (1.0 + 4.0 * momentum_scale * momentum_scale).sqrt());
        let restart_direction = momentum
            .iter()
            .zip(&previous)
            .zip(next.iter().zip(&previous))
            .map(|((&accelerated_value, &old), (&new, _))| (accelerated_value - old) * (new - old))
            .sum::<f64>()
            > 0.0;
        if restarted || restart_direction {
            momentum = next.clone();
            momentum_scale = 1.0;
        } else {
            let factor = (momentum_scale - 1.0) / raw_scale;
            momentum = next
                .iter()
                .zip(&previous)
                .map(|(&new, &old)| new + factor * (new - old))
                .collect();
            momentum_scale = raw_scale;
        }
        current = next;
        lipschitz = (accepted_lipschitz * 0.9).max(1e-10);
        objective_history.push(next_objective);
        iterations = iteration + 1;

        if let Some(path) = checkpoint_options.path.as_deref()
            && checkpoint_options.every > 0
            && iterations.is_multiple_of(checkpoint_options.every)
        {
            save_checkpoint(
                path,
                &CheckpointPayload {
                    format_version: 1,
                    data_fingerprint: fingerprint.clone(),
                    optimization_fingerprint: optimization_fingerprint.clone(),
                    feature_count: data.features(),
                    iteration: iterations,
                    coefficients: current.clone(),
                    momentum: momentum.clone(),
                    momentum_scale,
                    lipschitz,
                    objective_history: objective_history.clone(),
                },
            )?;
        }

        if max_change <= config.tolerance {
            converged = true;
            break;
        }
    }

    if let Some(path) = checkpoint_options.path.as_deref() {
        save_checkpoint(
            path,
            &CheckpointPayload {
                format_version: 1,
                data_fingerprint: fingerprint,
                optimization_fingerprint,
                feature_count: data.features(),
                iteration: iterations,
                coefficients: current.clone(),
                momentum,
                momentum_scale,
                lipschitz,
                objective_history: objective_history.clone(),
            },
        )?;
    }
    let state = backend.forward(&current)?;
    let final_objective = objective_from_state(data, &current, l1, l2, config.precision, &state)?;
    Ok(FistaReport {
        coefficients: current,
        predictions: state.groups,
        membership_predictions: state.memberships,
        iterations,
        max_parameter_change: max_change,
        final_lipschitz: lipschitz,
        objective: final_objective,
        objective_history,
        converged,
        resumed,
    })
}

fn save_checkpoint(path: &Path, checkpoint: &CheckpointPayload) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("creating checkpoint directory {}", parent.display()))?;
    }
    let payload = serde_json::to_string(checkpoint)?;
    let envelope = CheckpointEnvelope {
        format: "ppml-estimator-checkpoint-v1".to_owned(),
        checksum: hash(payload.as_bytes()).to_hex().to_string(),
        payload,
    };
    let (temporary, file) = create_checkpoint_temporary(path)?;
    {
        let mut writer = BufWriter::new(file);
        if let Err(error) = (|| -> Result<()> {
            serde_json::to_writer(&mut writer, &envelope)?;
            writer.flush()?;
            writer.get_ref().sync_all()?;
            Ok(())
        })() {
            drop(writer);
            let _ = fs::remove_file(&temporary);
            return Err(error);
        }
    }
    if let Err(error) = replace_file(&temporary, path)
        .with_context(|| format!("publishing checkpoint {}", path.display()))
    {
        let _ = fs::remove_file(&temporary);
        return Err(error);
    }
    Ok(())
}

fn create_checkpoint_temporary(path: &Path) -> Result<(PathBuf, File)> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("checkpoint");
    for _ in 0..100 {
        let nonce = CHECKPOINT_NONCE.fetch_add(1, Ordering::Relaxed);
        let temporary = parent.join(format!(".{file_name}.tmp.{}.{nonce}", std::process::id()));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
        {
            Ok(file) => return Ok((temporary, file)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("creating checkpoint {}", temporary.display()));
            }
        }
    }
    bail!(
        "could not allocate a unique temporary checkpoint beside {}",
        path.display()
    )
}

#[cfg(not(windows))]
fn replace_file(source: &Path, destination: &Path) -> std::io::Result<()> {
    fs::rename(source, destination)
}

#[cfg(windows)]
fn replace_file(source: &Path, destination: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;

    const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x8;

    #[link(name = "Kernel32")]
    unsafe extern "system" {
        fn MoveFileExW(
            existing_file_name: *const u16,
            new_file_name: *const u16,
            flags: u32,
        ) -> i32;
    }

    let source = source
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect::<Vec<_>>();
    let destination = destination
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect::<Vec<_>>();
    // SAFETY: both pointers refer to live, nul-terminated UTF-16 buffers for the
    // duration of the call. MoveFileExW does not retain either pointer.
    let result = unsafe {
        MoveFileExW(
            source.as_ptr(),
            destination.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    };
    if result == 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

fn load_checkpoint(path: &Path) -> Result<CheckpointPayload> {
    let metadata =
        fs::metadata(path).with_context(|| format!("reading checkpoint {}", path.display()))?;
    ensure!(
        metadata.len() <= MAX_CHECKPOINT_BYTES,
        "checkpoint exceeds the {} byte safety limit",
        MAX_CHECKPOINT_BYTES
    );
    let bytes = fs::read(path).with_context(|| format!("reading checkpoint {}", path.display()))?;
    let envelope: CheckpointEnvelope = serde_json::from_slice(&bytes)
        .with_context(|| format!("decoding checkpoint {}", path.display()))?;
    ensure!(
        envelope.format == "ppml-estimator-checkpoint-v1",
        "unsupported checkpoint format"
    );
    ensure!(
        hash(envelope.payload.as_bytes()).to_hex().as_str() == envelope.checksum,
        "checkpoint checksum mismatch"
    );
    let payload: CheckpointPayload = serde_json::from_str(&envelope.payload)?;
    ensure!(
        payload.format_version == 1,
        "unsupported checkpoint payload version"
    );
    Ok(payload)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::tiny_data;

    #[test]
    fn fista_objective_is_monotone() {
        let data = tiny_data();
        let report = solve_fista(
            &data,
            &[0.0, 0.05],
            &[0.0, 0.01],
            &FistaConfig {
                max_iterations: 100,
                tolerance: 1e-8,
                ..FistaConfig::default()
            },
            None,
            &CheckpointOptions::default(),
        )
        .unwrap();
        assert!(
            report
                .objective_history
                .windows(2)
                .all(|window| window[1] <= window[0] + 1e-11)
        );
        assert!(report.objective.is_finite());
    }

    #[test]
    fn strong_heredity_zeros_child_of_zero_parent() {
        let mut data = tiny_data();
        data.feature_orders.push(1);
        data.parent_offsets = vec![0, 0, 0, 1];
        data.parents = vec![1];
        data.reverse_offsets
            .push(*data.reverse_offsets.last().unwrap());
        let report = solve_fista(
            &data,
            &[0.0, 100.0, 0.001],
            &[0.0; 3],
            &FistaConfig {
                heredity: Heredity::Strong,
                max_iterations: 5,
                ..FistaConfig::default()
            },
            Some(&[0.0, 0.0, 1.0]),
            &CheckpointOptions::default(),
        )
        .unwrap();
        assert_eq!(report.coefficients[2], 0.0);
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn wgpu_fista_tracks_the_f32_oracle_when_an_adapter_exists() {
        let Some(device) = crate::gpu::available_devices().first().cloned() else {
            return;
        };
        let data = tiny_data();
        let l1 = [0.0, 0.05];
        let l2 = [0.0, 0.01];
        let cpu = solve_fista(
            &data,
            &l1,
            &l2,
            &FistaConfig {
                precision: Precision::F32,
                max_iterations: 100,
                tolerance: 1e-7,
                ..FistaConfig::default()
            },
            None,
            &CheckpointOptions::default(),
        )
        .expect("f32 oracle");
        let gpu = solve_fista(
            &data,
            &l1,
            &l2,
            &FistaConfig {
                precision: Precision::F32,
                gpu_device: Some(device.index.to_string()),
                max_iterations: 100,
                tolerance: 1e-7,
                ..FistaConfig::default()
            },
            None,
            &CheckpointOptions::default(),
        )
        .expect("WGPU fit");
        for (left, right) in gpu.predictions.iter().zip(cpu.predictions) {
            assert!((left - right).abs() < 2e-3);
        }
        assert!((gpu.objective - cpu.objective).abs() < 2e-3);
    }
}
