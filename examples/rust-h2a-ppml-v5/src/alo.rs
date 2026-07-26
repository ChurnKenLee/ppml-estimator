use anyhow::{Result, ensure};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::time::Instant;

use crate::data::PreparedData;
use crate::math::{
    HessianMode, KrylovConfig, KrylovMethod, MU_EPSILON, dot, fisher_hessian_vector_product,
    fisher_jacobi_diagonal, heredity_multipliers, mean_nll_gradient, minres,
    preconditioned_conjugate_gradient, smooth_hessian_vector_product, weighted_group_nll_gradient,
};
use crate::metrics::TimedOperation;
use crate::model::Model;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct AloConfig {
    pub hutchinson_samples: usize,
    pub cg_rtol: f64,
    pub cg_atol: f64,
    pub cg_max_steps: usize,
    pub damping: f64,
    pub active_threshold: f64,
    pub random_seed: u64,
    pub hessian_mode: HessianMode,
    pub krylov_method: KrylovMethod,
    pub use_preconditioner: bool,
}

impl Default for AloConfig {
    fn default() -> Self {
        Self {
            hutchinson_samples: 2,
            cg_rtol: 5e-2,
            cg_atol: 5e-2,
            cg_max_steps: 50,
            damping: 0.1,
            active_threshold: 1e-6,
            random_seed: 42,
            hessian_mode: HessianMode::Fisher,
            krylov_method: KrylovMethod::Pcg,
            use_preconditioner: true,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct AloWarmStart {
    trace_full: Vec<Vec<f64>>,
    adjoint_full: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetaReport {
    pub alo_score: f64,
    pub base_nll_mean: f64,
    pub trace_estimate: f64,
    pub grad_l1: Vec<f64>,
    pub grad_l2: Vec<f64>,
    pub active_parameters: usize,
    pub trace_cg_failures: usize,
    pub adjoint_cg_converged: bool,
    pub adjoint_cg_iterations: usize,
    pub trace_krylov_iterations: usize,
    pub hessian_mode: HessianMode,
    pub krylov_method: KrylovMethod,
}

fn active_indices(model: &Model, threshold: f64) -> Vec<usize> {
    std::iter::once(0)
        .chain(
            model
                .params
                .iter()
                .enumerate()
                .skip(1)
                .filter_map(|(index, value)| (value.abs() > threshold).then_some(index)),
        )
        .collect()
}

pub fn evaluate_alo_and_meta_gradients(
    model: &Model,
    data: &PreparedData,
    l1_rates: &[f64],
    l2_rates: &[f64],
    config: AloConfig,
) -> Result<MetaReport> {
    let mut warm_start = AloWarmStart::default();
    evaluate_alo_and_meta_gradients_warm(model, data, l1_rates, l2_rates, config, &mut warm_start)
}

pub fn evaluate_alo_and_meta_gradients_warm(
    model: &Model,
    data: &PreparedData,
    l1_rates: &[f64],
    l2_rates: &[f64],
    config: AloConfig,
    warm_start: &mut AloWarmStart,
) -> Result<MetaReport> {
    let started = Instant::now();
    ensure!(
        l1_rates.len() == model.layout.orders.len(),
        "L1 rate length mismatch"
    );
    ensure!(
        l2_rates.len() == model.layout.orders.len(),
        "L2 rate length mismatch"
    );
    ensure!(config.damping >= 0.0, "ALO damping cannot be negative");
    ensure!(
        config.active_threshold >= 0.0,
        "active threshold cannot be negative"
    );
    let state = model.forward(data)?;
    let base_nll_mean = state
        .mu
        .iter()
        .zip(&data.y)
        .enumerate()
        .map(|(group, (&mu, &y))| data.weight(group) * (mu - y * (mu + MU_EPSILON).ln()))
        .sum::<f64>()
        / data.weight_sum();
    let active = active_indices(model, config.active_threshold);
    let krylov_config = KrylovConfig {
        rtol: config.cg_rtol,
        atol: config.cg_atol,
        max_steps: config.cg_max_steps,
    };

    let active_operator = |reduced: &[f64]| -> Vec<f64> {
        let mut full = vec![0.0; model.layout.total];
        for (&index, &value) in active.iter().zip(reduced) {
            full[index] = value;
        }
        let hvp = match config.hessian_mode {
            HessianMode::Fisher => {
                fisher_hessian_vector_product(model, data, &state, l2_rates, &full)
            }
            HessianMode::Observed => {
                smooth_hessian_vector_product(model, data, &state, l2_rates, &full)
            }
        };
        active
            .iter()
            .zip(reduced)
            .map(|(&index, &value)| hvp[index] + config.damping * value)
            .collect()
    };

    let full_diagonal = if config.use_preconditioner {
        fisher_jacobi_diagonal(model, data, &state, l2_rates, config.damping)
    } else {
        vec![1.0; model.layout.total]
    };
    let diagonal = active
        .iter()
        .map(|&index| full_diagonal[index])
        .collect::<Vec<_>>();

    let solve = |right_hand_side: &[f64], initial: Option<&[f64]>| match config.krylov_method {
        KrylovMethod::Pcg => preconditioned_conjugate_gradient(
            active_operator,
            right_hand_side,
            initial,
            &diagonal,
            krylov_config,
        ),
        KrylovMethod::Minres => minres(
            active_operator,
            right_hand_side,
            initial,
            &diagonal,
            krylov_config,
        ),
    };

    let mut trace_total = 0.0;
    let mut trace_cg_failures = 0;
    let mut trace_krylov_iterations = 0;
    let mut rng = ChaCha8Rng::seed_from_u64(config.random_seed);
    warm_start
        .trace_full
        .resize_with(config.hutchinson_samples, || vec![0.0; model.layout.total]);
    for sample in 0..config.hutchinson_samples {
        let z = (0..data.num_groups)
            .map(|_| if rng.next_u64() & 1 == 0 { -1.0 } else { 1.0 })
            .collect::<Vec<_>>();
        let full_v = weighted_group_nll_gradient(model, data, &state, &z);
        let reduced_v = active
            .iter()
            .map(|&index| full_v[index])
            .collect::<Vec<_>>();
        let initial = active
            .iter()
            .map(|&index| warm_start.trace_full[sample][index])
            .collect::<Vec<_>>();
        let report = solve(&reduced_v, Some(&initial));
        trace_krylov_iterations += report.iterations;
        if report.breakdown
            || !report.converged
            || report.solution.iter().any(|value| !value.is_finite())
        {
            trace_cg_failures += 1;
        } else {
            trace_total += dot(&reduced_v, &report.solution);
            for (&index, &value) in active.iter().zip(&report.solution) {
                warm_start.trace_full[sample][index] = value;
            }
        }
    }
    let trace_estimate = if config.hutchinson_samples == 0 {
        0.0
    } else {
        trace_total / config.hutchinson_samples as f64
    };
    let alo_score = base_nll_mean + trace_estimate / data.weight_sum().powi(2);

    // The notebook stops the gradient through the stochastic leverage term. Its
    // outer cotangent is therefore the gradient of mean group NLL alone.
    let outer_gradient = mean_nll_gradient(model, data, &state);
    let adjoint_rhs = active
        .iter()
        .map(|&index| -outer_gradient[index])
        .collect::<Vec<_>>();
    if warm_start.adjoint_full.len() != model.layout.total {
        warm_start.adjoint_full = vec![0.0; model.layout.total];
    }
    let adjoint_initial = active
        .iter()
        .map(|&index| warm_start.adjoint_full[index])
        .collect::<Vec<_>>();
    let adjoint = solve(&adjoint_rhs, Some(&adjoint_initial));
    let mut full_adjoint = vec![0.0; model.layout.total];
    if !adjoint.breakdown
        && adjoint.converged
        && adjoint.solution.iter().all(|value| value.is_finite())
    {
        for (&index, &value) in active.iter().zip(&adjoint.solution) {
            full_adjoint[index] = value;
            warm_start.adjoint_full[index] = value;
        }
    }

    let multipliers = heredity_multipliers(&model.layout, data, &model.params);
    let mut grad_l1 = vec![0.0; model.layout.orders.len()];
    let mut grad_l2 = vec![0.0; model.layout.orders.len()];
    for (order_index, order) in model.layout.orders.iter().enumerate() {
        for (row, &multiplier) in multipliers[order_index].iter().enumerate().take(order.rows) {
            let base = model.layout.row_offset(order_index, row);
            for column in 0..model.layout.columns_per_row {
                let parameter = base + column;
                if model.params[parameter].abs() <= config.active_threshold {
                    continue;
                }
                grad_l1[order_index] +=
                    full_adjoint[parameter] * multiplier * model.params[parameter].signum();
                grad_l2[order_index] += full_adjoint[parameter] * 2.0 * model.params[parameter];
            }
        }
    }

    ensure!(alo_score.is_finite(), "ALO score is not finite");
    ensure!(
        grad_l1.iter().all(|value| value.is_finite()),
        "L1 meta-gradient is not finite"
    );
    ensure!(
        grad_l2.iter().all(|value| value.is_finite()),
        "L2 meta-gradient is not finite"
    );
    let report = MetaReport {
        alo_score,
        base_nll_mean,
        trace_estimate,
        grad_l1,
        grad_l2,
        active_parameters: active.len(),
        trace_cg_failures,
        adjoint_cg_converged: adjoint.converged,
        adjoint_cg_iterations: adjoint.iterations,
        trace_krylov_iterations,
        hessian_mode: config.hessian_mode,
        krylov_method: config.krylov_method,
    };
    data.timings.record(TimedOperation::Alo, started.elapsed());
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::synthetic_data;
    use crate::model::ParameterLayout;
    use crate::solver::{FistaConfig, solve_fista};

    #[test]
    fn alo_and_meta_gradients_are_finite() {
        let data = synthetic_data();
        let initial = Model::random(ParameterLayout::new(&data).unwrap(), 42);
        let fit = solve_fista(
            &initial,
            &data,
            &[0.01, 0.02, 0.04],
            &[0.005, 0.01, 0.02],
            FistaConfig {
                max_iterations: 100,
                tolerance: 1e-5,
                log_every: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let report = evaluate_alo_and_meta_gradients(
            &fit.model,
            &data,
            &[0.01, 0.02, 0.04],
            &[0.005, 0.01, 0.02],
            AloConfig {
                hutchinson_samples: 2,
                cg_rtol: 1e-6,
                cg_atol: 1e-6,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(report.alo_score.is_finite());
        assert_eq!(report.grad_l1.len(), 3);
        assert!(
            report
                .grad_l1
                .iter()
                .chain(&report.grad_l2)
                .all(|value| value.is_finite())
        );
    }
}
