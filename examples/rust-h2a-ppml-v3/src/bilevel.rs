use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Result, ensure};
use rayon::{ThreadPool, ThreadPoolBuilder};
use serde::{Deserialize, Serialize};

use crate::alo::{AloConfig, AloWarmStart, MetaReport, evaluate_alo_and_meta_gradients_warm};
use crate::checkpoint::{AdamState, Checkpoint, load_checkpoint, save_checkpoint};
use crate::data::PreparedData;
use crate::metrics::{DataDimensions, TimingSnapshot};
use crate::model::{Model, ParameterLayout};
use crate::solver::{FistaConfig, FistaReport, solve_fista};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct BilevelConfig {
    pub outer_iterations: usize,
    pub outer_tolerance: f64,
    pub patience: usize,
    pub meta_learning_rate: f64,
    pub meta_clip_norm: f64,
    pub outer_backtracking_steps: usize,
    pub outer_step_shrink: f64,
    pub outer_acceptance_tolerance: f64,
    /// Zero selects Rust's available parallelism.
    pub threads: usize,
    pub inner: FistaConfig,
    pub final_fit: FistaConfig,
    pub alo: AloConfig,
}

impl Default for BilevelConfig {
    fn default() -> Self {
        Self {
            outer_iterations: 1_000,
            outer_tolerance: 1e-3,
            patience: 50,
            meta_learning_rate: 0.01,
            meta_clip_norm: 1.0,
            outer_backtracking_steps: 3,
            outer_step_shrink: 0.5,
            outer_acceptance_tolerance: 1e-8,
            threads: 0,
            inner: FistaConfig::default(),
            final_fit: FistaConfig {
                max_iterations: 1_000,
                tolerance: 1e-6,
                ..FistaConfig::default()
            },
            alo: AloConfig::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct BilevelResult {
    pub best_l1: Vec<f64>,
    pub best_l2: Vec<f64>,
    pub best_alo: f64,
    pub outer_iterations_completed: usize,
    pub final_fit: FistaReport,
    pub dimensions: DataDimensions,
    pub timings: TimingSnapshot,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BilevelStepReport {
    pub iteration: usize,
    pub accepted: bool,
    pub outer_backtracks: usize,
    pub current_alo: f64,
    pub selected_alo: f64,
    pub best_alo: f64,
    pub wait: usize,
    pub l1_rates: Vec<f64>,
    pub l2_rates: Vec<f64>,
    pub inner_iterations: usize,
    pub inner_converged: bool,
    pub inner_lipschitz: f64,
    pub meta: MetaReport,
    pub dimensions: DataDimensions,
    pub timings: TimingSnapshot,
}

pub struct BilevelSession {
    data: Arc<PreparedData>,
    checkpoint_path: PathBuf,
    history_path: PathBuf,
    config: BilevelConfig,
    fingerprint: String,
    layout: ParameterLayout,
    iteration: usize,
    raw_l1: Vec<f64>,
    raw_l2: Vec<f64>,
    best_raw_l1: Vec<f64>,
    best_raw_l2: Vec<f64>,
    best_alo: f64,
    wait: usize,
    adam: AdamState,
    inner: Model,
    inner_lipschitz: f64,
    first_history_write: bool,
    alo_warm: AloWarmStart,
    pool: Arc<ThreadPool>,
}

fn softplus(value: f64) -> f64 {
    if value > 20.0 {
        value
    } else if value < -20.0 {
        value.exp()
    } else {
        value.exp().ln_1p()
    }
}

fn inverse_softplus(value: f64) -> f64 {
    (value.exp_m1() + 1e-8).ln()
}

fn sigmoid(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

fn actual_rates(raw_l1: &[f64], raw_l2: &[f64]) -> (Vec<f64>, Vec<f64>) {
    (
        raw_l1.iter().map(|&value| softplus(value)).collect(),
        raw_l2.iter().map(|&value| softplus(value) + 1e-4).collect(),
    )
}

fn adam_update(
    parameters: &mut [f64],
    gradients: &mut [f64],
    state: &mut AdamState,
    learning_rate: f64,
    clip_norm: f64,
) {
    let norm = gradients
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    if norm > clip_norm {
        let scale = clip_norm / norm;
        for gradient in gradients.iter_mut() {
            *gradient *= scale;
        }
    }
    state.step += 1;
    let beta1 = 0.9f64;
    let beta2 = 0.999f64;
    let correction1 = 1.0 - beta1.powi(state.step as i32);
    let correction2 = 1.0 - beta2.powi(state.step as i32);
    for index in 0..parameters.len() {
        state.first_moment[index] =
            beta1 * state.first_moment[index] + (1.0 - beta1) * gradients[index];
        state.second_moment[index] =
            beta2 * state.second_moment[index] + (1.0 - beta2) * gradients[index].powi(2);
        let first_hat = state.first_moment[index] / correction1;
        let second_hat = state.second_moment[index] / correction2;
        parameters[index] -= learning_rate * first_hat / (second_hat.sqrt() + 1e-8);
    }
}

fn append_history(path: &Path, fresh: bool, step: &BilevelStepReport) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    if fresh {
        let mut file = BufWriter::new(File::create(path)?);
        writeln!(
            file,
            "Step,ALO_CV_Score,Current_ALO,Accepted,Outer_Backtracks,Base_NLL,Trace_Estimate,Mean_L1_Penalty,Active_Parameters,Trace_Krylov_Iterations,Trace_Krylov_Failures,Adjoint_Converged,Adjoint_Iterations,Inner_Iterations,Inner_Lipschitz,Wait"
        )?;
        file.flush()?;
    }
    let mean_l1 = step.l1_rates.iter().sum::<f64>() / step.l1_rates.len() as f64;
    let mut file = BufWriter::new(OpenOptions::new().append(true).open(path)?);
    writeln!(
        file,
        "{},{:.12},{:.12},{},{},{:.12},{:.12},{:.12},{},{},{},{},{},{},{:.12},{}",
        step.iteration,
        step.selected_alo,
        step.current_alo,
        step.accepted,
        step.outer_backtracks,
        step.meta.base_nll_mean,
        step.meta.trace_estimate,
        mean_l1,
        step.meta.active_parameters,
        step.meta.trace_krylov_iterations,
        step.meta.trace_cg_failures,
        step.meta.adjoint_cg_converged,
        step.meta.adjoint_cg_iterations,
        step.inner_iterations,
        step.inner_lipschitz,
        step.wait,
    )?;
    file.flush()?;
    Ok(())
}

impl BilevelSession {
    pub fn new(
        data: PreparedData,
        checkpoint_path: impl Into<PathBuf>,
        history_path: impl Into<PathBuf>,
        config: BilevelConfig,
        reset: bool,
    ) -> Result<Self> {
        Self::new_shared(Arc::new(data), checkpoint_path, history_path, config, reset)
    }

    /// Construct a session around shared immutable data without copying the
    /// potentially very large Parquet-derived arrays.
    pub fn new_shared(
        data: Arc<PreparedData>,
        checkpoint_path: impl Into<PathBuf>,
        history_path: impl Into<PathBuf>,
        config: BilevelConfig,
        reset: bool,
    ) -> Result<Self> {
        data.validate()?;
        validate_config(config)?;
        let checkpoint_path = checkpoint_path.into();
        let history_path = history_path.into();
        let layout = ParameterLayout::new(&data)?;
        let orders = layout.orders.len();
        let fingerprint = data.fingerprint();
        let checkpoint_exists = checkpoint_path.exists() && !reset;

        let (
            iteration,
            raw_l1,
            raw_l2,
            best_raw_l1,
            best_raw_l2,
            best_alo,
            wait,
            adam,
            inner,
            inner_lipschitz,
        ) = if checkpoint_exists {
            let checkpoint = load_checkpoint(&checkpoint_path)?;
            checkpoint.validate(&fingerprint, layout.total, orders)?;
            eprintln!(
                "-> Resuming bilevel optimization at step {} (best ALO {:.6})",
                checkpoint.iteration, checkpoint.best_alo
            );
            (
                checkpoint.iteration,
                checkpoint.raw_l1,
                checkpoint.raw_l2,
                checkpoint.best_raw_l1,
                checkpoint.best_raw_l2,
                checkpoint.best_alo,
                checkpoint.wait,
                checkpoint.adam,
                Model::from_params(layout.clone(), checkpoint.inner_params)?,
                checkpoint.inner_lipschitz,
            )
        } else {
            if reset {
                let _ = fs::remove_file(&checkpoint_path);
            }
            let raw_l1 = (0..orders)
                .map(|index| inverse_softplus(0.01 * 2f64.powi(index as i32)))
                .collect::<Vec<_>>();
            let raw_l2 = (0..orders)
                .map(|index| inverse_softplus(0.005 * 2f64.powi(index as i32)))
                .collect::<Vec<_>>();
            let mut model = Model::zeros(layout.clone());
            let total_y = data.y.iter().sum::<f64>();
            let total_exposure = data.patch_exposure.iter().sum::<f64>();
            model.params[0] = ((total_y + 1e-8) / (total_exposure + 1e-8)).ln();
            eprintln!("-> Starting bilevel optimization from scratch");
            (
                0,
                raw_l1.clone(),
                raw_l2.clone(),
                raw_l1,
                raw_l2,
                f64::INFINITY,
                0,
                AdamState::zeros(orders * 2),
                model,
                config.inner.initial_lipschitz,
            )
        };

        let mut pool_builder = ThreadPoolBuilder::new().thread_name(|index| format!("h2a-{index}"));
        if config.threads > 0 {
            pool_builder = pool_builder.num_threads(config.threads);
        }
        let pool = Arc::new(pool_builder.build()?);
        Ok(Self {
            data,
            checkpoint_path,
            history_path,
            config,
            fingerprint,
            layout,
            iteration,
            raw_l1,
            raw_l2,
            best_raw_l1,
            best_raw_l2,
            best_alo,
            wait,
            adam,
            inner,
            inner_lipschitz,
            first_history_write: !checkpoint_exists,
            alo_warm: AloWarmStart::default(),
            pool,
        })
    }

    pub fn data(&self) -> &PreparedData {
        self.data.as_ref()
    }

    pub fn iteration(&self) -> usize {
        self.iteration
    }

    pub fn is_complete(&self) -> bool {
        self.iteration >= self.config.outer_iterations || self.wait >= self.config.patience
    }

    pub fn step(&mut self) -> Result<BilevelStepReport> {
        ensure!(!self.is_complete(), "bilevel session is already complete");
        let pool = Arc::clone(&self.pool);
        pool.install(|| self.step_inner())
    }

    pub fn run_steps(&mut self, steps: usize) -> Result<Vec<BilevelStepReport>> {
        let mut reports = Vec::new();
        for _ in 0..steps {
            if self.is_complete() {
                break;
            }
            reports.push(self.step()?);
        }
        Ok(reports)
    }

    fn step_inner(&mut self) -> Result<BilevelStepReport> {
        let orders = self.layout.orders.len();
        let (current_l1, current_l2) = actual_rates(&self.raw_l1, &self.raw_l2);
        let current_fit = solve_fista(
            &self.inner,
            &self.data,
            &current_l1,
            &current_l2,
            FistaConfig {
                initial_lipschitz: self.inner_lipschitz,
                ..self.config.inner
            },
        )?;
        let mut current_model = current_fit.model;
        let current_lipschitz = current_fit.final_lipschitz;
        let current_report = evaluate_alo_and_meta_gradients_warm(
            &current_model,
            &self.data,
            &current_l1,
            &current_l2,
            self.config.alo,
            &mut self.alo_warm,
        )?;

        let mut combined = self
            .raw_l1
            .iter()
            .chain(&self.raw_l2)
            .copied()
            .collect::<Vec<_>>();
        let previous_combined = combined.clone();
        let mut raw_gradients = current_report
            .grad_l1
            .iter()
            .enumerate()
            .map(|(index, gradient)| gradient * sigmoid(self.raw_l1[index]))
            .chain(
                current_report
                    .grad_l2
                    .iter()
                    .enumerate()
                    .map(|(index, gradient)| gradient * sigmoid(self.raw_l2[index])),
            )
            .collect::<Vec<_>>();
        let mut proposed_adam = self.adam.clone();
        adam_update(
            &mut combined,
            &mut raw_gradients,
            &mut proposed_adam,
            self.config.meta_learning_rate,
            self.config.meta_clip_norm,
        );
        let delta = combined
            .iter()
            .zip(&previous_combined)
            .map(|(new, old)| new - old)
            .collect::<Vec<_>>();

        let mut accepted = false;
        let mut selected_backtracks = self.config.outer_backtracking_steps;
        let mut selected_report = current_report.clone();
        let mut selected_fit_iterations = current_fit.iterations;
        let mut selected_fit_converged = current_fit.converged;
        let mut selected_lipschitz = current_lipschitz;
        let mut selected_l1 = current_l1.clone();
        let mut selected_l2 = current_l2.clone();
        let mut selected_warm = self.alo_warm.clone();

        for backtrack in 0..=self.config.outer_backtracking_steps {
            let scale = self.config.outer_step_shrink.powi(backtrack as i32);
            let candidate_combined = previous_combined
                .iter()
                .zip(&delta)
                .map(|(current, delta)| current + scale * delta)
                .collect::<Vec<_>>();
            let candidate_raw_l1 = &candidate_combined[..orders];
            let candidate_raw_l2 = &candidate_combined[orders..];
            let (candidate_l1, candidate_l2) = actual_rates(candidate_raw_l1, candidate_raw_l2);
            let candidate_fit = solve_fista(
                &current_model,
                &self.data,
                &candidate_l1,
                &candidate_l2,
                FistaConfig {
                    initial_lipschitz: current_lipschitz,
                    ..self.config.inner
                },
            )?;
            let mut candidate_warm = self.alo_warm.clone();
            let candidate_report = evaluate_alo_and_meta_gradients_warm(
                &candidate_fit.model,
                &self.data,
                &candidate_l1,
                &candidate_l2,
                self.config.alo,
                &mut candidate_warm,
            )?;
            if candidate_report.alo_score
                <= current_report.alo_score + self.config.outer_acceptance_tolerance
            {
                accepted = true;
                selected_backtracks = backtrack;
                selected_report = candidate_report;
                selected_fit_iterations = candidate_fit.iterations;
                selected_fit_converged = candidate_fit.converged;
                selected_lipschitz = candidate_fit.final_lipschitz;
                selected_l1 = candidate_l1;
                selected_l2 = candidate_l2;
                selected_warm = candidate_warm;
                current_model = candidate_fit.model;
                self.raw_l1.copy_from_slice(candidate_raw_l1);
                self.raw_l2.copy_from_slice(candidate_raw_l2);
                self.adam = proposed_adam;
                break;
            }
        }

        self.inner = current_model;
        self.inner_lipschitz = selected_lipschitz;
        self.alo_warm = selected_warm;
        if selected_report.alo_score < self.best_alo - self.config.outer_tolerance {
            self.best_alo = selected_report.alo_score;
            self.best_raw_l1.clone_from(&self.raw_l1);
            self.best_raw_l2.clone_from(&self.raw_l2);
            self.wait = 0;
        } else {
            self.wait += 1;
        }

        let step_iteration = self.iteration;
        self.iteration += 1;
        let dimensions = self
            .data
            .dimensions(self.layout.total, selected_report.active_parameters);
        let step = BilevelStepReport {
            iteration: step_iteration,
            accepted,
            outer_backtracks: selected_backtracks,
            current_alo: current_report.alo_score,
            selected_alo: selected_report.alo_score,
            best_alo: self.best_alo,
            wait: self.wait,
            l1_rates: selected_l1,
            l2_rates: selected_l2,
            inner_iterations: selected_fit_iterations,
            inner_converged: selected_fit_converged,
            inner_lipschitz: selected_lipschitz,
            meta: selected_report,
            dimensions,
            timings: self.data.timings.snapshot(),
        };
        eprintln!(
            "Step {} | ALO={:.6} | best={:.6} | accepted={} | outer backtracks={} | active={} | P={} S={} U={} | wait={}/{}",
            step.iteration,
            step.selected_alo,
            step.best_alo,
            step.accepted,
            step.outer_backtracks,
            step.meta.active_parameters,
            step.dimensions.patches,
            step.dimensions.signatures,
            step.dimensions.soil_cells,
            step.wait,
            self.config.patience,
        );
        append_history(&self.history_path, self.first_history_write, &step)?;
        self.first_history_write = false;
        self.save()?;
        Ok(step)
    }

    fn save(&self) -> Result<()> {
        save_checkpoint(
            &self.checkpoint_path,
            &Checkpoint {
                format_version: Checkpoint::FORMAT_VERSION,
                iteration: self.iteration,
                data_fingerprint: self.fingerprint.clone(),
                parameter_count: self.layout.total,
                raw_l1: self.raw_l1.clone(),
                raw_l2: self.raw_l2.clone(),
                best_raw_l1: self.best_raw_l1.clone(),
                best_raw_l2: self.best_raw_l2.clone(),
                best_alo: self.best_alo,
                wait: self.wait,
                adam: self.adam.clone(),
                inner_params: self.inner.params.clone(),
                inner_lipschitz: self.inner_lipschitz,
            },
        )
    }

    pub fn finish(&mut self) -> Result<BilevelResult> {
        let (best_l1, best_l2) = actual_rates(&self.best_raw_l1, &self.best_raw_l2);
        eprintln!("-> Refitting at the best accepted hyperparameters");
        let pool = Arc::clone(&self.pool);
        let final_fit = pool.install(|| {
            solve_fista(
                &self.inner,
                &self.data,
                &best_l1,
                &best_l2,
                FistaConfig {
                    initial_lipschitz: self.inner_lipschitz,
                    ..self.config.final_fit
                },
            )
        })?;
        let active = final_fit
            .model
            .params
            .iter()
            .enumerate()
            .filter(|(index, value)| *index == 0 || value.abs() > self.config.alo.active_threshold)
            .count();
        Ok(BilevelResult {
            best_l1,
            best_l2,
            best_alo: self.best_alo,
            outer_iterations_completed: self.iteration,
            dimensions: self.data.dimensions(self.layout.total, active),
            timings: self.data.timings.snapshot(),
            final_fit,
        })
    }
}

fn validate_config(config: BilevelConfig) -> Result<()> {
    ensure!(
        config.outer_iterations > 0,
        "outer iteration count must be positive"
    );
    ensure!(config.patience > 0, "patience must be positive");
    ensure!(
        config.meta_learning_rate > 0.0,
        "meta learning rate must be positive"
    );
    ensure!(
        config.meta_clip_norm > 0.0,
        "meta clip norm must be positive"
    );
    ensure!(
        config.outer_step_shrink > 0.0 && config.outer_step_shrink < 1.0,
        "outer step shrink must lie strictly between zero and one"
    );
    ensure!(
        config.outer_acceptance_tolerance >= 0.0,
        "outer acceptance tolerance cannot be negative"
    );
    Ok(())
}

pub fn run_bilevel_optimization(
    data: &PreparedData,
    checkpoint_path: &Path,
    history_path: &Path,
    config: BilevelConfig,
    reset: bool,
) -> Result<BilevelResult> {
    let mut session =
        BilevelSession::new(data.clone(), checkpoint_path, history_path, config, reset)?;
    while !session.is_complete() {
        session.step()?;
    }
    session.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::synthetic_data;

    fn tiny_config(outer_iterations: usize) -> BilevelConfig {
        BilevelConfig {
            outer_iterations,
            patience: 10,
            outer_tolerance: 1e-6,
            outer_backtracking_steps: 1,
            threads: 2,
            inner: FistaConfig {
                max_iterations: 40,
                tolerance: 1e-4,
                log_every: 0,
                ..Default::default()
            },
            final_fit: FistaConfig {
                max_iterations: 60,
                tolerance: 1e-5,
                log_every: 0,
                ..Default::default()
            },
            alo: AloConfig {
                hutchinson_samples: 1,
                cg_rtol: 1e-3,
                cg_atol: 1e-3,
                cg_max_steps: 50,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    #[test]
    fn checkpoint_resume_reaches_requested_iteration() {
        let data = synthetic_data();
        let base = std::env::temp_dir().join(format!("h2a-ppml-test-{}", std::process::id()));
        fs::create_dir_all(&base).unwrap();
        let checkpoint = base.join("checkpoint.json");
        let history = base.join("history.csv");
        let first =
            run_bilevel_optimization(&data, &checkpoint, &history, tiny_config(1), true).unwrap();
        assert_eq!(first.outer_iterations_completed, 1);
        let second =
            run_bilevel_optimization(&data, &checkpoint, &history, tiny_config(2), false).unwrap();
        assert_eq!(second.outer_iterations_completed, 2);
        assert!(
            second
                .final_fit
                .model
                .params
                .iter()
                .all(|value| value.is_finite())
        );
        let _ = fs::remove_dir_all(base);
    }

    #[test]
    fn stateful_session_only_accepts_nonworsening_reported_alo() {
        let data = synthetic_data();
        let base = std::env::temp_dir().join(format!("h2a-session-test-{}", std::process::id()));
        fs::create_dir_all(&base).unwrap();
        let mut session = BilevelSession::new(
            data,
            base.join("checkpoint.json"),
            base.join("history.csv"),
            tiny_config(1),
            true,
        )
        .unwrap();
        let report = session.step().unwrap();
        if report.accepted {
            assert!(
                report.selected_alo
                    <= report.current_alo + session.config.outer_acceptance_tolerance
            );
        } else {
            assert_eq!(report.selected_alo, report.current_alo);
        }
        let _ = fs::remove_dir_all(base);
    }
}
