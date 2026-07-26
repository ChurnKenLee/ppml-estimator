use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use crate::alo::{AloConfig, MetaReport, evaluate_alo_and_meta_gradients};
use crate::checkpoint::{AdamState, Checkpoint, load_checkpoint, save_checkpoint};
use crate::data::PreparedData;
use crate::model::{Model, ParameterLayout};
use crate::solver::{FistaConfig, FistaReport, solve_fista};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct BilevelConfig {
    pub outer_iterations: usize,
    pub outer_tolerance: f64,
    pub patience: usize,
    pub meta_learning_rate: f64,
    pub meta_clip_norm: f64,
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

fn append_history(
    path: &Path,
    fresh: bool,
    iteration: usize,
    report: &MetaReport,
    l1_rates: &[f64],
    wait: usize,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    if fresh {
        let mut file = BufWriter::new(File::create(path)?);
        writeln!(
            file,
            "Step,ALO_CV_Score,Base_NLL,Trace_Estimate,Mean_L1_Penalty,Active_Parameters,Trace_CG_Failures,Adjoint_CG_Converged,Wait"
        )?;
        file.flush()?;
    }
    let mean_l1 = l1_rates.iter().sum::<f64>() / l1_rates.len() as f64;
    let mut file = BufWriter::new(OpenOptions::new().append(true).open(path)?);
    writeln!(
        file,
        "{iteration},{:.12},{:.12},{:.12},{:.12},{},{},{},{}",
        report.alo_score,
        report.base_nll_mean,
        report.trace_estimate,
        mean_l1,
        report.active_parameters,
        report.trace_cg_failures,
        report.adjoint_cg_converged,
        wait,
    )?;
    file.flush()?;
    Ok(())
}

pub fn run_bilevel_optimization(
    data: &PreparedData,
    checkpoint_path: &Path,
    history_path: &Path,
    config: BilevelConfig,
    reset: bool,
) -> Result<BilevelResult> {
    data.validate()?;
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

    let layout = ParameterLayout::new(data)?;
    let orders = layout.orders.len();
    let fingerprint = data.fingerprint();
    let checkpoint_exists = checkpoint_path.exists() && !reset;

    let (
        mut iteration,
        mut raw_l1,
        mut raw_l2,
        mut best_raw_l1,
        mut best_raw_l2,
        mut best_alo,
        mut wait,
        mut adam,
        mut inner,
    ) = if checkpoint_exists {
        let checkpoint = load_checkpoint(checkpoint_path)?;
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
        )
    } else {
        if reset {
            let _ = fs::remove_file(checkpoint_path);
        }
        let raw_l1 = (0..orders)
            .map(|index| inverse_softplus(0.01 * 2f64.powi(index as i32)))
            .collect::<Vec<_>>();
        let raw_l2 = (0..orders)
            .map(|index| inverse_softplus(0.005 * 2f64.powi(index as i32)))
            .collect::<Vec<_>>();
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
            Model::random(layout.clone(), 42),
        )
    };

    let mut first_history_write = !checkpoint_exists;
    while iteration < config.outer_iterations && wait < config.patience {
        let (l1_rates, l2_rates) = actual_rates(&raw_l1, &raw_l2);
        let fit = solve_fista(&inner, data, &l1_rates, &l2_rates, config.inner)?;
        inner = fit.model;
        let report =
            evaluate_alo_and_meta_gradients(&inner, data, &l1_rates, &l2_rates, config.alo)?;

        if report.alo_score < best_alo - config.outer_tolerance {
            best_alo = report.alo_score;
            best_raw_l1.clone_from(&raw_l1);
            best_raw_l2.clone_from(&raw_l2);
            wait = 0;
        } else {
            wait += 1;
        }

        eprintln!(
            "Step {iteration} | ALO={:.6} | best={best_alo:.6} | active={} | mean L1={:.6} | wait={wait}/{}",
            report.alo_score,
            report.active_parameters,
            l1_rates.iter().sum::<f64>() / orders as f64,
            config.patience,
        );
        append_history(
            history_path,
            first_history_write,
            iteration,
            &report,
            &l1_rates,
            wait,
        )?;
        first_history_write = false;

        let mut combined = raw_l1.iter().chain(&raw_l2).copied().collect::<Vec<_>>();
        let mut raw_gradients = report
            .grad_l1
            .iter()
            .enumerate()
            .map(|(index, gradient)| gradient * sigmoid(raw_l1[index]))
            .chain(
                report
                    .grad_l2
                    .iter()
                    .enumerate()
                    .map(|(index, gradient)| gradient * sigmoid(raw_l2[index])),
            )
            .collect::<Vec<_>>();
        adam_update(
            &mut combined,
            &mut raw_gradients,
            &mut adam,
            config.meta_learning_rate,
            config.meta_clip_norm,
        );
        raw_l1.copy_from_slice(&combined[..orders]);
        raw_l2.copy_from_slice(&combined[orders..]);
        iteration += 1;

        save_checkpoint(
            checkpoint_path,
            &Checkpoint {
                format_version: Checkpoint::FORMAT_VERSION,
                iteration,
                data_fingerprint: fingerprint.clone(),
                parameter_count: layout.total,
                raw_l1: raw_l1.clone(),
                raw_l2: raw_l2.clone(),
                best_raw_l1: best_raw_l1.clone(),
                best_raw_l2: best_raw_l2.clone(),
                best_alo,
                wait,
                adam: adam.clone(),
                inner_params: inner.params.clone(),
            },
        )?;
    }

    let (best_l1, best_l2) = actual_rates(&best_raw_l1, &best_raw_l2);
    eprintln!("-> Refitting at the best hyperparameters");
    let final_fit = solve_fista(&inner, data, &best_l1, &best_l2, config.final_fit)?;
    Ok(BilevelResult {
        best_l1,
        best_l2,
        best_alo,
        outer_iterations_completed: iteration,
        final_fit,
    })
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
}
