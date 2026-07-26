use std::collections::BTreeMap;

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use crate::data::PreparedData;
use crate::math::{
    HessianMode, fisher_diagonal, hessian_vector_product, mean_nll_gradient,
    weighted_group_gradient,
};
use crate::model::{Precision, forward, nll};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct AloConfig {
    pub hutchinson_samples: usize,
    pub relative_tolerance: f64,
    pub absolute_tolerance: f64,
    pub max_steps: usize,
    pub damping: f64,
    pub active_threshold: f64,
    pub random_seed: u64,
    pub hessian: String,
}

impl Default for AloConfig {
    fn default() -> Self {
        Self {
            hutchinson_samples: 4,
            relative_tolerance: 1e-5,
            absolute_tolerance: 1e-7,
            max_steps: 200,
            damping: 0.1,
            active_threshold: 1e-7,
            random_seed: 42,
            hessian: "fisher".to_owned(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetaReport {
    pub alo_score: f64,
    pub base_nll: f64,
    pub trace_estimate: f64,
    pub orders: Vec<i8>,
    pub grad_l1: Vec<f64>,
    pub grad_l2: Vec<f64>,
    pub active_parameters: usize,
    pub trace_failures: usize,
    pub trace_krylov_iterations: usize,
    pub adjoint_converged: bool,
    pub adjoint_iterations: usize,
    pub hessian: String,
    pub krylov_method: String,
}

#[derive(Clone, Copy)]
struct KrylovConfig {
    relative_tolerance: f64,
    absolute_tolerance: f64,
    max_steps: usize,
}

#[derive(Clone, Debug)]
struct KrylovReport {
    solution: Vec<f64>,
    iterations: usize,
    converged: bool,
    breakdown: bool,
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn norm(vector: &[f64]) -> f64 {
    dot(vector, vector).sqrt()
}

fn pcg(
    operator: &impl Fn(&[f64]) -> Vec<f64>,
    right_hand_side: &[f64],
    diagonal: &[f64],
    config: KrylovConfig,
) -> KrylovReport {
    let size = right_hand_side.len();
    let mut solution = vec![0.0; size];
    let mut residual = right_hand_side.to_vec();
    let mut preconditioned = residual
        .iter()
        .zip(diagonal)
        .map(|(&value, &diagonal)| value / diagonal)
        .collect::<Vec<_>>();
    let mut direction = preconditioned.clone();
    let mut residual_inner = dot(&residual, &preconditioned);
    let threshold = config.absolute_tolerance + config.relative_tolerance * norm(right_hand_side);
    if norm(&residual) <= threshold {
        return KrylovReport {
            solution,
            iterations: 0,
            converged: true,
            breakdown: false,
        };
    }
    let mut iterations = 0;
    let mut breakdown = false;
    for step in 0..config.max_steps {
        let applied = operator(&direction);
        let denominator = dot(&direction, &applied);
        if !denominator.is_finite() || denominator <= f64::EPSILON {
            breakdown = true;
            break;
        }
        let alpha = residual_inner / denominator;
        for index in 0..size {
            solution[index] += alpha * direction[index];
            residual[index] -= alpha * applied[index];
        }
        iterations = step + 1;
        if norm(&residual) <= threshold {
            break;
        }
        preconditioned = residual
            .iter()
            .zip(diagonal)
            .map(|(&value, &diagonal)| value / diagonal)
            .collect();
        let next_inner = dot(&residual, &preconditioned);
        if !next_inner.is_finite() || next_inner <= 0.0 {
            breakdown = true;
            break;
        }
        let beta = next_inner / residual_inner;
        for index in 0..size {
            direction[index] = preconditioned[index] + beta * direction[index];
        }
        residual_inner = next_inner;
    }
    KrylovReport {
        solution,
        iterations,
        converged: !breakdown && norm(&residual) <= threshold,
        breakdown,
    }
}

fn minres(
    operator: &impl Fn(&[f64]) -> Vec<f64>,
    right_hand_side: &[f64],
    diagonal: &[f64],
    config: KrylovConfig,
) -> KrylovReport {
    let size = right_hand_side.len();
    let mut solution = vec![0.0; size];
    let mut r1 = right_hand_side.to_vec();
    let mut y = r1
        .iter()
        .zip(diagonal)
        .map(|(&value, &diagonal)| value / diagonal)
        .collect::<Vec<_>>();
    let beta1_squared = dot(&r1, &y);
    let raw_threshold =
        config.absolute_tolerance + config.relative_tolerance * norm(right_hand_side);
    if norm(&r1) <= raw_threshold {
        return KrylovReport {
            solution,
            iterations: 0,
            converged: true,
            breakdown: false,
        };
    }
    if !beta1_squared.is_finite() || beta1_squared <= 0.0 {
        return KrylovReport {
            solution,
            iterations: 0,
            converged: false,
            breakdown: true,
        };
    }

    let beta1 = beta1_squared.sqrt();
    let preconditioned_rhs_norm = right_hand_side
        .iter()
        .zip(diagonal)
        .map(|(&value, &diagonal)| value * value / diagonal)
        .sum::<f64>()
        .sqrt();
    let threshold = config.absolute_tolerance + config.relative_tolerance * preconditioned_rhs_norm;
    let mut old_beta = 0.0;
    let mut beta = beta1;
    let mut dbar = 0.0;
    let mut epsilon = 0.0;
    let mut phi_bar = beta1;
    let mut cosine = -1.0;
    let mut sine = 0.0;
    let mut w = vec![0.0; size];
    let mut w2 = vec![0.0; size];
    let mut r2 = r1.clone();
    let mut iterations = 0;
    let mut breakdown = false;

    for iteration in 0..config.max_steps {
        if beta <= f64::EPSILON || !beta.is_finite() {
            breakdown = true;
            break;
        }
        let v = y.iter().map(|value| value / beta).collect::<Vec<_>>();
        let mut next_y = operator(&v);
        if iteration >= 1 {
            let factor = beta / old_beta;
            for index in 0..size {
                next_y[index] -= factor * r1[index];
            }
        }
        let alpha = dot(&v, &next_y);
        for index in 0..size {
            next_y[index] -= alpha / beta * r2[index];
        }
        r1 = r2;
        r2 = next_y;
        y = r2
            .iter()
            .zip(diagonal)
            .map(|(&value, &diagonal)| value / diagonal)
            .collect();
        old_beta = beta;
        let beta_squared = dot(&r2, &y);
        if !beta_squared.is_finite() || beta_squared < 0.0 {
            breakdown = true;
            break;
        }
        beta = beta_squared.sqrt();

        let old_epsilon = epsilon;
        let delta = cosine * dbar + sine * alpha;
        let gamma_bar = sine * dbar - cosine * alpha;
        epsilon = sine * beta;
        dbar = -cosine * beta;
        let gamma = gamma_bar.hypot(beta).max(f64::EPSILON);
        cosine = gamma_bar / gamma;
        sine = beta / gamma;
        let phi = cosine * phi_bar;
        phi_bar *= sine;

        let w1 = w2;
        w2 = w;
        w = (0..size)
            .map(|index| (v[index] - old_epsilon * w1[index] - delta * w2[index]) / gamma)
            .collect();
        for index in 0..size {
            solution[index] += phi * w[index];
        }
        iterations = iteration + 1;
        if phi_bar.abs() <= threshold {
            break;
        }
    }
    let residual = right_hand_side
        .iter()
        .zip(operator(&solution))
        .map(|(&rhs, applied)| rhs - applied)
        .collect::<Vec<_>>();
    KrylovReport {
        solution,
        iterations,
        converged: !breakdown && norm(&residual) <= raw_threshold,
        breakdown,
    }
}

fn next_random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

pub fn evaluate_alo(
    data: &PreparedData,
    coefficients: &[f64],
    l2: &[f64],
    precision: Precision,
    config: &AloConfig,
) -> Result<MetaReport> {
    ensure!(
        config.hutchinson_samples > 0,
        "ALO needs at least one Hutchinson sample"
    );
    ensure!(
        config.relative_tolerance.is_finite() && config.relative_tolerance > 0.0,
        "ALO relative tolerance must be positive"
    );
    ensure!(
        config.absolute_tolerance.is_finite() && config.absolute_tolerance > 0.0,
        "ALO absolute tolerance must be positive"
    );
    ensure!(config.max_steps > 0, "ALO max_steps must be positive");
    ensure!(
        config.damping.is_finite() && config.damping >= 0.0,
        "ALO damping must be finite and nonnegative"
    );
    ensure!(
        config.active_threshold.is_finite() && config.active_threshold >= 0.0,
        "ALO active threshold must be finite and nonnegative"
    );
    let mode = match config.hessian.as_str() {
        "fisher" => HessianMode::Fisher,
        "observed" => HessianMode::Observed,
        _ => anyhow::bail!("hessian must be 'fisher' or 'observed'"),
    };
    ensure!(
        mode == HessianMode::Fisher || precision == Precision::F64,
        "observed Hessian is available only with f64 CPU precision"
    );

    let state = forward(data, coefficients, precision)?;
    let base_nll = nll(data, &state, precision);
    let active = (0..data.features())
        .filter(|&feature| {
            data.feature_orders[feature] == -1
                || coefficients[feature].abs() > config.active_threshold
        })
        .collect::<Vec<_>>();
    let diagonal_full = fisher_diagonal(data, &state, l2, config.damping);
    let diagonal = active
        .iter()
        .map(|&feature| diagonal_full[feature])
        .collect::<Vec<_>>();
    let operator = |reduced: &[f64]| {
        let mut full = vec![0.0; data.features()];
        for (&feature, &value) in active.iter().zip(reduced) {
            full[feature] = value;
        }
        let mut result = hessian_vector_product(data, &state, l2, &full, precision, mode);
        for feature in 0..data.features() {
            result[feature] += config.damping * full[feature];
        }
        active
            .iter()
            .map(|&feature| result[feature])
            .collect::<Vec<_>>()
    };
    let krylov_config = KrylovConfig {
        relative_tolerance: config.relative_tolerance,
        absolute_tolerance: config.absolute_tolerance,
        max_steps: config.max_steps,
    };
    let solve = |right_hand_side: &[f64]| match mode {
        HessianMode::Fisher => pcg(&operator, right_hand_side, &diagonal, krylov_config),
        HessianMode::Observed => minres(&operator, right_hand_side, &diagonal, krylov_config),
    };

    let mut random_state = config.random_seed.max(1);
    let mut trace_total = 0.0;
    let mut trace_failures = 0;
    let mut trace_krylov_iterations = 0;
    for _ in 0..config.hutchinson_samples {
        let signs = (0..data.num_groups)
            .map(|_| {
                if next_random(&mut random_state) & 1 == 0 {
                    -1.0
                } else {
                    1.0
                }
            })
            .collect::<Vec<_>>();
        let full_right = weighted_group_gradient(data, &state, &signs, precision);
        let right = active
            .iter()
            .map(|&feature| full_right[feature])
            .collect::<Vec<_>>();
        let report = solve(&right);
        trace_krylov_iterations += report.iterations;
        if report.breakdown
            || !report.converged
            || report.solution.iter().any(|value| !value.is_finite())
        {
            trace_failures += 1;
        } else {
            trace_total += dot(&right, &report.solution);
        }
    }
    let trace_estimate = trace_total / config.hutchinson_samples as f64;
    let alo_score = base_nll + trace_estimate / data.weight_sum().powi(2);

    let full_outer_gradient = mean_nll_gradient(data, &state, precision);
    let adjoint_right = active
        .iter()
        .map(|&feature| -full_outer_gradient[feature])
        .collect::<Vec<_>>();
    let adjoint = solve(&adjoint_right);
    let mut full_adjoint = vec![0.0; data.features()];
    if adjoint.converged
        && !adjoint.breakdown
        && adjoint.solution.iter().all(|value| value.is_finite())
    {
        for (&feature, &value) in active.iter().zip(&adjoint.solution) {
            full_adjoint[feature] = value;
        }
    }

    let mut gradients = BTreeMap::<i8, (f64, f64)>::new();
    for feature in 0..data.features() {
        let order = data.feature_orders[feature];
        if order < 0 || coefficients[feature].abs() <= config.active_threshold {
            continue;
        }
        let entry = gradients.entry(order).or_default();
        entry.0 += full_adjoint[feature] * coefficients[feature].signum();
        entry.1 += full_adjoint[feature] * 2.0 * coefficients[feature];
    }
    for &order in &data.feature_orders {
        if order >= 0 {
            gradients.entry(order).or_default();
        }
    }
    let orders = gradients.keys().copied().collect::<Vec<_>>();
    let grad_l1 = gradients
        .values()
        .map(|gradient| gradient.0)
        .collect::<Vec<_>>();
    let grad_l2 = gradients
        .values()
        .map(|gradient| gradient.1)
        .collect::<Vec<_>>();
    ensure!(
        alo_score.is_finite()
            && grad_l1
                .iter()
                .chain(&grad_l2)
                .all(|value| value.is_finite()),
        "ALO evaluation produced NaN or infinity"
    );
    Ok(MetaReport {
        alo_score,
        base_nll,
        trace_estimate,
        orders,
        grad_l1,
        grad_l2,
        active_parameters: active.len(),
        trace_failures,
        trace_krylov_iterations,
        adjoint_converged: adjoint.converged,
        adjoint_iterations: adjoint.iterations,
        hessian: config.hessian.clone(),
        krylov_method: match mode {
            HessianMode::Fisher => "pcg",
            HessianMode::Observed => "minres",
        }
        .to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::tiny_data;
    use crate::solver::{CheckpointOptions, FistaConfig, solve_fista};

    #[test]
    fn alo_report_is_finite() {
        let data = tiny_data();
        let l1 = [0.0, 0.01];
        let l2 = [0.0, 0.01];
        let fit = solve_fista(
            &data,
            &l1,
            &l2,
            &FistaConfig::default(),
            None,
            &CheckpointOptions::default(),
        )
        .unwrap();
        let report = evaluate_alo(
            &data,
            &fit.coefficients,
            &l2,
            Precision::F64,
            &AloConfig {
                hutchinson_samples: 2,
                ..AloConfig::default()
            },
        )
        .unwrap();
        assert!(report.alo_score.is_finite());
        assert_eq!(report.orders, vec![0]);
    }
}
