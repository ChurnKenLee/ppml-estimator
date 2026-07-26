//! Alternating Direction Method of Multipliers for the compositional H-2A objective.
//!
//! ADMM splits the smooth likelihood/ridge block from the strong-heredity L1
//! block with the consensus constraint `x = z`. The smooth subproblem uses a
//! damped Fisher-PCG direction and an objective-decreasing line search.

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use crate::data::PreparedData;
use crate::math::{
    dot, fisher_hessian_vector_product, fisher_jacobi_diagonal, full_objective,
    preconditioned_conjugate_gradient, proximal_step, smooth_value, smooth_value_and_gradient,
};
use crate::model::Model;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SolverMethod {
    #[default]
    Fista,
    Admm,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct AdmmConfig {
    pub max_iterations: usize,
    pub absolute_tolerance: f64,
    pub relative_tolerance: f64,
    /// Norm tolerance for the original nonsplit KKT conditions.
    pub stationarity_tolerance: f64,
    pub initial_rho: f64,
    pub adaptive_rho: bool,
    pub residual_balance: f64,
    pub rho_scale: f64,
    pub minimum_rho: f64,
    pub maximum_rho: f64,
    /// Standard over-relaxation lies in `(0, 2)`; `1` disables it.
    pub over_relaxation: f64,
    pub x_max_iterations: usize,
    pub x_gradient_tolerance: f64,
    pub x_cg_rtol: f64,
    pub x_cg_atol: f64,
    pub x_cg_max_steps: usize,
    pub x_damping: f64,
    pub line_search_steps: usize,
    pub log_every: usize,
}

impl Default for AdmmConfig {
    fn default() -> Self {
        Self {
            max_iterations: 1_000,
            absolute_tolerance: 1e-5,
            relative_tolerance: 1e-4,
            stationarity_tolerance: 1e-4,
            initial_rho: 1.0,
            adaptive_rho: true,
            residual_balance: 10.0,
            rho_scale: 2.0,
            minimum_rho: 1e-8,
            maximum_rho: 1e8,
            over_relaxation: 1.5,
            x_max_iterations: 20,
            x_gradient_tolerance: 1e-6,
            x_cg_rtol: 1e-6,
            x_cg_atol: 1e-9,
            x_cg_max_steps: 200,
            x_damping: 1e-8,
            line_search_steps: 30,
            log_every: 50,
        }
    }
}

impl AdmmConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.max_iterations > 0,
            "ADMM max iterations must be positive"
        );
        ensure!(
            self.absolute_tolerance >= 0.0
                && self.relative_tolerance >= 0.0
                && self.stationarity_tolerance >= 0.0,
            "ADMM tolerances cannot be negative"
        );
        ensure!(
            self.initial_rho > 0.0 && self.initial_rho.is_finite(),
            "ADMM rho must be positive"
        );
        ensure!(
            self.residual_balance > 1.0 && self.rho_scale > 1.0,
            "invalid adaptive-rho controls"
        );
        ensure!(
            self.minimum_rho > 0.0 && self.maximum_rho >= self.minimum_rho,
            "invalid ADMM rho bounds"
        );
        ensure!(
            self.over_relaxation > 0.0 && self.over_relaxation < 2.0,
            "ADMM over-relaxation must lie strictly between zero and two"
        );
        ensure!(
            self.x_max_iterations > 0 && self.x_cg_max_steps > 0,
            "ADMM smooth solve needs positive iteration limits"
        );
        ensure!(
            self.x_gradient_tolerance >= 0.0
                && self.x_cg_rtol >= 0.0
                && self.x_cg_atol >= 0.0
                && self.x_damping >= 0.0,
            "invalid ADMM smooth-solve tolerance"
        );
        ensure!(
            self.line_search_steps > 0,
            "ADMM line search must be enabled"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdmmState {
    pub smooth_parameters: Vec<f64>,
    pub consensus_parameters: Vec<f64>,
    pub scaled_dual: Vec<f64>,
    pub rho: f64,
}

impl AdmmState {
    pub fn from_parameters(parameters: &[f64], rho: f64) -> Self {
        Self {
            smooth_parameters: parameters.to_vec(),
            consensus_parameters: parameters.to_vec(),
            scaled_dual: vec![0.0; parameters.len()],
            rho,
        }
    }

    pub fn validate(&self, parameters: usize) -> Result<()> {
        ensure!(
            self.smooth_parameters.len() == parameters
                && self.consensus_parameters.len() == parameters
                && self.scaled_dual.len() == parameters,
            "ADMM warm-state shape mismatch"
        );
        ensure!(
            self.rho.is_finite() && self.rho > 0.0,
            "ADMM warm-state rho is invalid"
        );
        ensure!(
            self.smooth_parameters
                .iter()
                .chain(&self.consensus_parameters)
                .chain(&self.scaled_dual)
                .all(|value| value.is_finite()),
            "ADMM warm state contains a non-finite value"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdmmReport {
    pub model: Model,
    pub iterations: usize,
    pub converged: bool,
    pub full_objective: f64,
    pub primal_residual_norm: f64,
    pub dual_residual_norm: f64,
    pub primal_tolerance: f64,
    pub dual_tolerance: f64,
    pub stationarity_residual_norm: f64,
    pub stationarity_tolerance: f64,
    pub rho: f64,
    pub rho_updates: usize,
    pub smooth_iterations: usize,
    pub cg_iterations: usize,
    pub cg_failures: usize,
    pub state: AdmmState,
}

fn norm(values: &[f64]) -> f64 {
    dot(values, values).sqrt()
}

fn augmented_value(
    model: &Model,
    data: &PreparedData,
    l2_rates: &[f64],
    consensus: &[f64],
    scaled_dual: &[f64],
    rho: f64,
) -> Result<f64> {
    let quadratic = model
        .params
        .iter()
        .zip(consensus)
        .zip(scaled_dual)
        .map(|((&x, &z), &u)| {
            let residual = x - z + u;
            residual * residual
        })
        .sum::<f64>();
    Ok(smooth_value(model, data, l2_rates)? + 0.5 * rho * quadratic)
}

#[allow(clippy::too_many_arguments)]
fn smooth_subproblem(
    initial: &[f64],
    layout: &crate::model::ParameterLayout,
    data: &PreparedData,
    l2_rates: &[f64],
    consensus: &[f64],
    scaled_dual: &[f64],
    rho: f64,
    config: AdmmConfig,
) -> Result<(Vec<f64>, usize, usize, usize)> {
    let mut parameters = initial.to_vec();
    let mut completed = 0;
    let mut cg_iterations = 0;
    let mut cg_failures = 0;
    for iteration in 0..config.x_max_iterations {
        let model = Model::from_params(layout.clone(), parameters.clone())?;
        let (_, mut gradient, state) = smooth_value_and_gradient(&model, data, l2_rates)?;
        for index in 0..parameters.len() {
            gradient[index] += rho * (parameters[index] - consensus[index] + scaled_dual[index]);
        }
        let gradient_norm = norm(&gradient);
        if gradient_norm <= config.x_gradient_tolerance * (1.0 + norm(&parameters)).max(1.0) {
            break;
        }
        let diagonal = fisher_jacobi_diagonal(&model, data, &state, l2_rates, config.x_damping)
            .into_iter()
            .map(|value| value + rho)
            .collect::<Vec<_>>();
        let rhs = gradient.iter().map(|value| -value).collect::<Vec<_>>();
        let report = preconditioned_conjugate_gradient(
            |direction| {
                let mut applied =
                    fisher_hessian_vector_product(&model, data, &state, l2_rates, direction);
                for (value, &input) in applied.iter_mut().zip(direction) {
                    *value += (rho + config.x_damping) * input;
                }
                applied
            },
            &rhs,
            None,
            &diagonal,
            crate::math::KrylovConfig {
                rtol: config.x_cg_rtol,
                atol: config.x_cg_atol,
                max_steps: config.x_cg_max_steps,
            },
        );
        cg_iterations += report.iterations;
        let mut direction = report.solution;
        if !report.converged
            || report.breakdown
            || direction.iter().any(|value| !value.is_finite())
            || dot(&gradient, &direction) >= 0.0
        {
            cg_failures += 1;
            direction = gradient
                .iter()
                .zip(&diagonal)
                .map(|(&value, &diagonal)| -value / diagonal)
                .collect();
        }
        let base = augmented_value(&model, data, l2_rates, consensus, scaled_dual, rho)?;
        let directional_derivative = dot(&gradient, &direction).min(-1e-16);
        let mut step = 1.0;
        let mut accepted = None;
        for _ in 0..config.line_search_steps {
            let candidate = parameters
                .iter()
                .zip(&direction)
                .map(|(&value, &direction)| value + step * direction)
                .collect::<Vec<_>>();
            let candidate_model = Model::from_params(layout.clone(), candidate.clone())?;
            let candidate_value = augmented_value(
                &candidate_model,
                data,
                l2_rates,
                consensus,
                scaled_dual,
                rho,
            )?;
            if candidate_value <= base + 1e-4 * step * directional_derivative {
                accepted = Some(candidate);
                break;
            }
            step *= 0.5;
        }
        let Some(candidate) = accepted else {
            break;
        };
        parameters = candidate;
        completed = iteration + 1;
    }
    Ok((parameters, completed, cg_iterations, cg_failures))
}

pub fn solve_admm(
    initial: &Model,
    data: &PreparedData,
    l1_rates: &[f64],
    l2_rates: &[f64],
    config: AdmmConfig,
    warm_start: Option<AdmmState>,
) -> Result<AdmmReport> {
    config.validate()?;
    data.validate()?;
    ensure!(
        l1_rates.len() == initial.layout.orders.len()
            && l2_rates.len() == initial.layout.orders.len(),
        "ADMM penalty-rate length mismatch"
    );
    let parameters = initial.layout.total;
    let mut state = warm_start
        .unwrap_or_else(|| AdmmState::from_parameters(&initial.params, config.initial_rho));
    state.validate(parameters)?;
    state.rho = state.rho.clamp(config.minimum_rho, config.maximum_rho);
    let mut primal_residual_norm = f64::INFINITY;
    let mut dual_residual_norm = f64::INFINITY;
    let mut primal_tolerance = f64::INFINITY;
    let mut dual_tolerance = f64::INFINITY;
    let mut stationarity_residual_norm = f64::INFINITY;
    let mut stationarity_tolerance = f64::INFINITY;
    let mut iterations = 0;
    let mut rho_updates = 0;
    let mut smooth_iterations = 0;
    let mut cg_iterations = 0;
    let mut cg_failures = 0;
    let mut converged = false;

    for iteration in 0..config.max_iterations {
        let (smooth, inner_iterations, inner_cg, inner_failures) = smooth_subproblem(
            &state.smooth_parameters,
            &initial.layout,
            data,
            l2_rates,
            &state.consensus_parameters,
            &state.scaled_dual,
            state.rho,
            config,
        )?;
        state.smooth_parameters = smooth;
        smooth_iterations += inner_iterations;
        cg_iterations += inner_cg;
        cg_failures += inner_failures;

        let previous_consensus = state.consensus_parameters.clone();
        let relaxed = state
            .smooth_parameters
            .iter()
            .zip(&previous_consensus)
            .map(|(&x, &old_z)| config.over_relaxation * x + (1.0 - config.over_relaxation) * old_z)
            .collect::<Vec<_>>();
        let prox_input = relaxed
            .iter()
            .zip(&state.scaled_dual)
            .map(|(&x, &u)| x + u)
            .collect::<Vec<_>>();
        state.consensus_parameters = proximal_step(
            &initial.layout,
            data,
            &prox_input,
            state.rho.recip(),
            l1_rates,
        );
        for (index, &relaxed_value) in relaxed.iter().enumerate() {
            state.scaled_dual[index] += relaxed_value - state.consensus_parameters[index];
        }

        let primal = state
            .smooth_parameters
            .iter()
            .zip(&state.consensus_parameters)
            .map(|(&x, &z)| x - z)
            .collect::<Vec<_>>();
        let dual = state
            .consensus_parameters
            .iter()
            .zip(&previous_consensus)
            .map(|(&z, &old_z)| state.rho * (z - old_z))
            .collect::<Vec<_>>();
        primal_residual_norm = norm(&primal);
        dual_residual_norm = norm(&dual);
        primal_tolerance = (parameters as f64).sqrt() * config.absolute_tolerance
            + config.relative_tolerance
                * norm(&state.smooth_parameters).max(norm(&state.consensus_parameters));
        dual_tolerance = (parameters as f64).sqrt() * config.absolute_tolerance
            + config.relative_tolerance * state.rho * norm(&state.scaled_dual);
        let consensus_model =
            Model::from_params(initial.layout.clone(), state.consensus_parameters.clone())?;
        let (_, smooth_gradient, _) = smooth_value_and_gradient(&consensus_model, data, l2_rates)?;
        let multipliers =
            crate::math::heredity_multipliers(&initial.layout, data, &state.consensus_parameters);
        let mut stationarity = vec![smooth_gradient[0]];
        for (order_index, order) in initial.layout.orders.iter().enumerate() {
            for (row, &multiplier) in multipliers[order_index].iter().enumerate().take(order.rows) {
                let base = initial.layout.row_offset(order_index, row);
                let rate = l1_rates[order_index] * multiplier;
                for (parameter, &gradient) in smooth_gradient
                    .iter()
                    .enumerate()
                    .skip(base)
                    .take(initial.layout.columns_per_row)
                {
                    let coefficient = state.consensus_parameters[parameter];
                    stationarity.push(if coefficient.abs() > 1e-10 {
                        gradient + rate * coefficient.signum()
                    } else {
                        gradient.signum() * (gradient.abs() - rate).max(0.0)
                    });
                }
            }
        }
        stationarity_residual_norm = norm(&stationarity);
        stationarity_tolerance = (parameters as f64).sqrt() * config.stationarity_tolerance;
        iterations = iteration + 1;

        if config.log_every > 0 && (iteration == 0 || iterations % config.log_every == 0) {
            let model =
                Model::from_params(initial.layout.clone(), state.consensus_parameters.clone())?;
            let objective = full_objective(&model, data, l1_rates, l2_rates)?;
            eprintln!(
                "      ADMM iter {iterations}: objective={objective:.6}, primal={primal_residual_norm:.3e}/{primal_tolerance:.3e}, dual={dual_residual_norm:.3e}/{dual_tolerance:.3e}, stationarity={stationarity_residual_norm:.3e}/{stationarity_tolerance:.3e}, rho={:.3e}",
                state.rho
            );
        }
        if primal_residual_norm <= primal_tolerance
            && dual_residual_norm <= dual_tolerance
            && stationarity_residual_norm <= stationarity_tolerance
        {
            converged = true;
            break;
        }
        if config.adaptive_rho {
            let old_rho = state.rho;
            if primal_residual_norm > config.residual_balance * dual_residual_norm {
                state.rho = (state.rho * config.rho_scale).min(config.maximum_rho);
            } else if dual_residual_norm > config.residual_balance * primal_residual_norm {
                state.rho = (state.rho / config.rho_scale).max(config.minimum_rho);
            }
            if state.rho != old_rho {
                let dual_scale = old_rho / state.rho;
                for value in &mut state.scaled_dual {
                    *value *= dual_scale;
                }
                rho_updates += 1;
            }
        }
    }
    let model = Model::from_params(initial.layout.clone(), state.consensus_parameters.clone())?;
    let objective = full_objective(&model, data, l1_rates, l2_rates)?;
    Ok(AdmmReport {
        model,
        iterations,
        converged,
        full_objective: objective,
        primal_residual_norm,
        dual_residual_norm,
        primal_tolerance,
        dual_tolerance,
        stationarity_residual_norm,
        stationarity_tolerance,
        rho: state.rho,
        rho_updates,
        smooth_iterations,
        cg_iterations,
        cg_failures,
        state,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::synthetic_data;
    use crate::model::ParameterLayout;
    use crate::solver::{FistaConfig, solve_fista};

    #[test]
    fn admm_matches_fista_objective_and_residuals() {
        let data = synthetic_data();
        let initial = Model::zeros(ParameterLayout::new(&data).unwrap());
        let l1 = [0.01, 0.02, 0.04];
        let l2 = [0.005, 0.01, 0.02];
        let fista = solve_fista(
            &initial,
            &data,
            &l1,
            &l2,
            FistaConfig {
                max_iterations: 1_000,
                tolerance: 1e-8,
                log_every: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let admm = solve_admm(
            &initial,
            &data,
            &l1,
            &l2,
            AdmmConfig {
                max_iterations: 1_000,
                absolute_tolerance: 1e-5,
                relative_tolerance: 1e-4,
                stationarity_tolerance: 1e-4,
                log_every: 0,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert!(
            admm.converged,
            "primal={}/{}, dual={}/{}, stationarity={}/{}",
            admm.primal_residual_norm,
            admm.primal_tolerance,
            admm.dual_residual_norm,
            admm.dual_tolerance,
            admm.stationarity_residual_norm,
            admm.stationarity_tolerance
        );
        assert!(admm.primal_residual_norm <= admm.primal_tolerance);
        assert!(admm.dual_residual_norm <= admm.dual_tolerance);
        assert!(
            (admm.full_objective - fista.full_objective).abs() < 2e-2,
            "ADMM={} ({} iterations), FISTA={}",
            admm.full_objective,
            admm.iterations,
            fista.full_objective
        );
    }

    #[test]
    fn admm_warm_state_round_trip_is_valid() {
        let data = synthetic_data();
        let initial = Model::zeros(ParameterLayout::new(&data).unwrap());
        let first = solve_admm(
            &initial,
            &data,
            &[0.01, 0.02, 0.04],
            &[0.005, 0.01, 0.02],
            AdmmConfig {
                max_iterations: 2,
                log_every: 0,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        let resumed = solve_admm(
            &first.model,
            &data,
            &[0.01, 0.02, 0.04],
            &[0.005, 0.01, 0.02],
            AdmmConfig {
                max_iterations: 2,
                log_every: 0,
                ..Default::default()
            },
            Some(first.state),
        )
        .unwrap();
        assert!(resumed.full_objective.is_finite());
    }
}
