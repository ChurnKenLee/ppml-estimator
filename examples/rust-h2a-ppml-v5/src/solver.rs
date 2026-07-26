use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::time::Instant;

use crate::data::PreparedData;
use crate::math::{dot, full_objective, proximal_step, smooth_value, smooth_value_and_gradient};
use crate::metrics::TimedOperation;
use crate::model::Model;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct FistaConfig {
    pub max_iterations: usize,
    pub tolerance: f64,
    pub initial_lipschitz: f64,
    pub backtracking_growth: f64,
    pub max_backtracking_steps: usize,
    pub log_every: usize,
}

impl Default for FistaConfig {
    fn default() -> Self {
        Self {
            max_iterations: 500,
            tolerance: 1e-4,
            initial_lipschitz: 1.0,
            backtracking_growth: 1.5,
            max_backtracking_steps: 20,
            log_every: 50,
        }
    }
}

#[derive(Clone, Debug)]
pub struct FistaReport {
    pub model: Model,
    pub iterations: usize,
    pub max_parameter_change: f64,
    pub final_lipschitz: f64,
    pub full_objective: f64,
    pub converged: bool,
}

pub fn solve_fista(
    initial: &Model,
    data: &PreparedData,
    l1_rates: &[f64],
    l2_rates: &[f64],
    config: FistaConfig,
) -> Result<FistaReport> {
    let started = Instant::now();
    ensure!(
        config.max_iterations > 0,
        "FISTA needs at least one iteration"
    );
    ensure!(config.tolerance > 0.0, "FISTA tolerance must be positive");
    ensure!(
        config.initial_lipschitz > 0.0,
        "initial Lipschitz estimate must be positive"
    );
    ensure!(
        config.backtracking_growth > 1.0,
        "backtracking growth must be greater than one"
    );
    ensure!(
        l1_rates.len() == initial.layout.orders.len(),
        "L1 rate length mismatch"
    );
    ensure!(
        l2_rates.len() == initial.layout.orders.len(),
        "L2 rate length mismatch"
    );

    let mut current = initial.params.clone();
    let mut momentum = current.clone();
    let mut t = 1.0f64;
    let mut lipschitz = config.initial_lipschitz;
    let mut max_change = f64::INFINITY;
    let mut iterations = 0;

    for iteration in 0..config.max_iterations {
        let previous = current.clone();
        let momentum_model = Model::from_params(initial.layout.clone(), momentum.clone())?;
        let (loss_at_momentum, gradient, _) =
            smooth_value_and_gradient(&momentum_model, data, l2_rates)?;

        let mut final_lipschitz = lipschitz;
        let mut next = Vec::new();
        let mut used_backtracking = 0;
        for search_step in 0..=config.max_backtracking_steps {
            let step_size = final_lipschitz.recip();
            let gradient_step = momentum
                .iter()
                .zip(&gradient)
                .map(|(parameter, derivative)| parameter - step_size * derivative)
                .collect::<Vec<_>>();
            let candidate =
                proximal_step(&initial.layout, data, &gradient_step, step_size, l1_rates);
            let candidate_model = Model::from_params(initial.layout.clone(), candidate.clone())?;
            let candidate_loss = smooth_value(&candidate_model, data, l2_rates)?;
            let difference = candidate
                .iter()
                .zip(&momentum)
                .map(|(candidate, momentum)| candidate - momentum)
                .collect::<Vec<_>>();
            let upper_bound = loss_at_momentum
                + dot(&gradient, &difference)
                + 0.5 * final_lipschitz * dot(&difference, &difference);
            next = candidate;
            used_backtracking = search_step;
            if candidate_loss <= upper_bound + 1e-10 * (1.0 + upper_bound.abs())
                || search_step == config.max_backtracking_steps
            {
                break;
            }
            final_lipschitz *= config.backtracking_growth;
        }

        lipschitz = (0.9 * final_lipschitz).max(1e-8);
        max_change = next
            .iter()
            .zip(&previous)
            .map(|(new, old)| (new - old).abs())
            .fold(0.0f64, f64::max);

        let restart = dot(
            &momentum
                .iter()
                .zip(&previous)
                .map(|(y, old)| y - old)
                .collect::<Vec<_>>(),
            &next
                .iter()
                .zip(&previous)
                .map(|(new, old)| new - old)
                .collect::<Vec<_>>(),
        ) > 0.0;
        let raw_t_next = 0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt());
        let t_next = if restart { 1.0 } else { raw_t_next };
        let factor = (t - 1.0) / t_next;
        momentum = if restart {
            next.clone()
        } else {
            next.iter()
                .zip(&previous)
                .map(|(new, old)| new + factor * (new - old))
                .collect()
        };
        current = next;
        t = t_next;
        iterations = iteration + 1;

        if config.log_every > 0 && (iteration == 0 || iterations % config.log_every == 0) {
            let model = Model::from_params(initial.layout.clone(), current.clone())?;
            let objective = full_objective(&model, data, l1_rates, l2_rates)?;
            eprintln!(
                "      FISTA iter {iterations}: objective={objective:.6}, max_change={max_change:.3e}, L={final_lipschitz:.3e}, backtracks={used_backtracking}"
            );
        }
        if max_change < config.tolerance {
            break;
        }
    }

    let model = Model::from_params(initial.layout.clone(), current)?;
    let objective = full_objective(&model, data, l1_rates, l2_rates)?;
    let report = FistaReport {
        model,
        iterations,
        max_parameter_change: max_change,
        final_lipschitz: lipschitz,
        full_objective: objective,
        converged: max_change < config.tolerance,
    };
    data.timings
        .record(TimedOperation::Fista, started.elapsed());
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::synthetic_data;
    use crate::model::ParameterLayout;

    #[test]
    fn fista_returns_finite_sparse_fit() {
        let data = synthetic_data();
        let initial = Model::random(ParameterLayout::new(&data).unwrap(), 42);
        let before =
            full_objective(&initial, &data, &[0.01, 0.02, 0.04], &[0.005, 0.01, 0.02]).unwrap();
        let report = solve_fista(
            &initial,
            &data,
            &[0.01, 0.02, 0.04],
            &[0.005, 0.01, 0.02],
            FistaConfig {
                max_iterations: 150,
                tolerance: 1e-6,
                log_every: 0,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(report.full_objective.is_finite());
        assert!(report.full_objective < before);
        assert!(
            report
                .model
                .params
                .iter()
                .skip(1)
                .any(|value| *value == 0.0)
        );
    }
}
