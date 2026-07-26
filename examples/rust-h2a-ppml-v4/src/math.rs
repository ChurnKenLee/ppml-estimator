use anyhow::{Result, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::time::Instant;

use crate::data::PreparedData;
use crate::metrics::TimedOperation;
use crate::model::{ForwardState, Model, ParameterLayout, factorize_vector, factorized_patch_dot};

pub const MU_EPSILON: f64 = 1e-7;

pub fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

pub fn squared_norm(vector: &[f64]) -> f64 {
    dot(vector, vector)
}

pub fn smooth_value(model: &Model, data: &PreparedData, l2_rates: &[f64]) -> Result<f64> {
    let state = model.forward(data)?;
    smooth_value_from_state(model, data, l2_rates, &state)
}

pub fn smooth_value_from_state(
    model: &Model,
    data: &PreparedData,
    l2_rates: &[f64],
    state: &ForwardState,
) -> Result<f64> {
    validate_rates(model, l2_rates)?;
    let nll = state
        .mu
        .iter()
        .zip(&data.y)
        .enumerate()
        .map(|(group, (&mu, &y))| data.weight(group) * (mu - y * (mu + MU_EPSILON).ln()))
        .sum::<f64>()
        / data.weight_sum();
    let mut ridge = 0.0;
    for (order_index, order) in model.layout.orders.iter().enumerate() {
        let end = order.offset + order.rows * model.layout.columns_per_row;
        ridge += l2_rates[order_index]
            * model.params[order.offset..end]
                .iter()
                .map(|value| value * value)
                .sum::<f64>();
    }
    let value = nll + ridge;
    ensure!(value.is_finite(), "smooth objective is not finite");
    Ok(value)
}

pub fn smooth_value_and_gradient(
    model: &Model,
    data: &PreparedData,
    l2_rates: &[f64],
) -> Result<(f64, Vec<f64>, ForwardState)> {
    let state = model.forward(data)?;
    let value = smooth_value_from_state(model, data, l2_rates, &state)?;
    let mut gradient = mean_nll_gradient(model, data, &state);
    add_ridge_gradient(&model.layout, &model.params, l2_rates, &mut gradient);
    ensure!(
        gradient.iter().all(|x| x.is_finite()),
        "smooth gradient is not finite"
    );
    Ok((value, gradient, state))
}

pub fn mean_nll_gradient(model: &Model, data: &PreparedData, state: &ForwardState) -> Vec<f64> {
    let started = Instant::now();
    let scale = 1.0 / data.weight_sum();
    let coefficients = (0..data.n_patches())
        .into_par_iter()
        .map(|patch| {
            if !state.unclipped[patch] {
                return 0.0;
            }
            let group = data.group_ids[patch];
            let derivative = 1.0 - data.y[group] / (state.mu[group] + MU_EPSILON);
            scale * data.weight(group) * derivative * state.workers[patch]
        })
        .collect::<Vec<_>>();
    let gradient = accumulate_signature_features(&model.layout, data, &coefficients, false);
    data.timings
        .record(TimedOperation::Gradient, started.elapsed());
    gradient
}

pub fn weighted_group_nll_gradient(
    model: &Model,
    data: &PreparedData,
    state: &ForwardState,
    group_weights: &[f64],
) -> Vec<f64> {
    assert_eq!(group_weights.len(), data.num_groups);
    let started = Instant::now();
    let coefficients = (0..data.n_patches())
        .into_par_iter()
        .map(|patch| {
            if !state.unclipped[patch] {
                return 0.0;
            }
            let group = data.group_ids[patch];
            let derivative = 1.0 - data.y[group] / (state.mu[group] + MU_EPSILON);
            data.weight(group) * group_weights[group] * derivative * state.workers[patch]
        })
        .collect::<Vec<_>>();
    let gradient = accumulate_signature_features(&model.layout, data, &coefficients, false);
    data.timings
        .record(TimedOperation::Gradient, started.elapsed());
    gradient
}

fn aggregate_patch_coefficients(
    data: &PreparedData,
    coefficients: &[f64],
) -> (f64, Vec<f64>, Vec<f64>) {
    coefficients
        .par_iter()
        .enumerate()
        .fold(
            || {
                (
                    0.0,
                    vec![0.0; data.group_signature_pairs.len()],
                    vec![0.0; data.n_soil_cells()],
                )
            },
            |mut local, (patch, &coefficient)| {
                local.0 += coefficient;
                local.1[data.patch_group_signature_ids[patch]] += coefficient;
                local.2[data.soil_cell_ids[patch]] += coefficient;
                local
            },
        )
        .reduce(
            || {
                (
                    0.0,
                    vec![0.0; data.group_signature_pairs.len()],
                    vec![0.0; data.n_soil_cells()],
                )
            },
            |mut left, right| {
                left.0 += right.0;
                for (left, right) in left.1.iter_mut().zip(right.1) {
                    *left += right;
                }
                for (left, right) in left.2.iter_mut().zip(right.2) {
                    *left += right;
                }
                left
            },
        )
}

pub fn accumulate_signature_features(
    layout: &ParameterLayout,
    data: &PreparedData,
    coefficients: &[f64],
    square_features: bool,
) -> Vec<f64> {
    assert_eq!(coefficients.len(), data.n_patches());
    let (bias, pair_coefficients, soil_coefficients) =
        aggregate_patch_coefficients(data, coefficients);
    let columns = layout.columns_per_row;
    let patch_offset = 1 + data.d_county;
    let mut combined = vec![0.0; data.n_signatures() * columns];
    for (pair_index, pair) in data.group_signature_pairs.iter().enumerate() {
        let coefficient = pair_coefficients[pair_index];
        let base = pair.signature * columns;
        combined[base] += coefficient;
        for column in 0..data.d_county {
            let value = data.x_county[pair.group * data.d_county + column];
            combined[base + 1 + column] += coefficient
                * if square_features {
                    value * value
                } else {
                    value
                };
        }
    }
    for (soil, &coefficient) in soil_coefficients.iter().enumerate() {
        let signature = data.soil_signature_ids[soil];
        let base = signature * columns;
        for column in 0..data.d_patch {
            let value = data.x_patch[soil * data.d_patch + column];
            combined[base + patch_offset + column] += coefficient
                * if square_features {
                    value * value
                } else {
                    value
                };
        }
    }

    let mut target = vec![0.0; layout.total];
    target[0] = bias;
    let terms = data.signatures.terms_per_signature();
    for signature in 0..data.n_signatures() {
        let combined_row = &combined[signature * columns..(signature + 1) * columns];
        for order_index in 0..data.orders.len() {
            let start = data.signatures.order_offsets[order_index];
            let end = data.signatures.order_offsets[order_index + 1];
            for term in start..end {
                let row = data.signatures.rows[signature * terms + term];
                let base = layout.row_offset(order_index, row);
                for column in 0..columns {
                    target[base + column] += combined_row[column];
                }
            }
        }
    }
    target
}

pub fn smooth_hessian_vector_product(
    model: &Model,
    data: &PreparedData,
    state: &ForwardState,
    l2_rates: &[f64],
    vector: &[f64],
) -> Vec<f64> {
    assert_eq!(vector.len(), model.layout.total);
    let started = Instant::now();
    let factorized = factorize_vector(&model.layout, vector, data);
    let patch_direction = (0..data.n_patches())
        .into_par_iter()
        .map(|patch| {
            if state.unclipped[patch] {
                factorized_patch_dot(&factorized, data, patch, vector[0])
            } else {
                0.0
            }
        })
        .collect::<Vec<_>>();
    let mu_direction = patch_direction
        .par_iter()
        .enumerate()
        .fold(
            || vec![0.0; data.num_groups],
            |mut local, (patch, &direction)| {
                local[data.group_ids[patch]] += state.workers[patch] * direction;
                local
            },
        )
        .reduce(
            || vec![0.0; data.num_groups],
            |mut left, right| {
                for (left, right) in left.iter_mut().zip(right) {
                    *left += right;
                }
                left
            },
        );

    let scale = 1.0 / data.weight_sum();
    let coefficients = (0..data.n_patches())
        .into_par_iter()
        .map(|patch| {
            if !state.unclipped[patch] {
                return 0.0;
            }
            let group = data.group_ids[patch];
            let denominator = state.mu[group] + MU_EPSILON;
            let first = 1.0 - data.y[group] / denominator;
            let first_direction = data.y[group] * mu_direction[group] / (denominator * denominator);
            scale
                * data.weight(group)
                * state.workers[patch]
                * (first * patch_direction[patch] + first_direction)
        })
        .collect::<Vec<_>>();
    let mut result = accumulate_signature_features(&model.layout, data, &coefficients, false);
    add_ridge_gradient(&model.layout, vector, l2_rates, &mut result);
    data.timings
        .record(TimedOperation::HessianVectorProduct, started.elapsed());
    result
}

pub fn fisher_hessian_vector_product(
    model: &Model,
    data: &PreparedData,
    state: &ForwardState,
    l2_rates: &[f64],
    vector: &[f64],
) -> Vec<f64> {
    assert_eq!(vector.len(), model.layout.total);
    let started = Instant::now();
    let factorized = factorize_vector(&model.layout, vector, data);
    let patch_direction = (0..data.n_patches())
        .into_par_iter()
        .map(|patch| {
            if state.unclipped[patch] {
                factorized_patch_dot(&factorized, data, patch, vector[0])
            } else {
                0.0
            }
        })
        .collect::<Vec<_>>();
    let mu_direction = patch_direction
        .par_iter()
        .enumerate()
        .fold(
            || vec![0.0; data.num_groups],
            |mut local, (patch, &direction)| {
                local[data.group_ids[patch]] += state.workers[patch] * direction;
                local
            },
        )
        .reduce(
            || vec![0.0; data.num_groups],
            |mut left, right| {
                for (left, right) in left.iter_mut().zip(right) {
                    *left += right;
                }
                left
            },
        );
    let scale = 1.0 / data.weight_sum();
    let coefficients = (0..data.n_patches())
        .into_par_iter()
        .map(|patch| {
            if !state.unclipped[patch] {
                return 0.0;
            }
            let group = data.group_ids[patch];
            scale * data.weight(group) * state.workers[patch] * mu_direction[group]
                / (state.mu[group] + MU_EPSILON)
        })
        .collect::<Vec<_>>();
    let mut result = accumulate_signature_features(&model.layout, data, &coefficients, false);
    add_ridge_gradient(&model.layout, vector, l2_rates, &mut result);
    data.timings
        .record(TimedOperation::HessianVectorProduct, started.elapsed());
    result
}

pub fn fisher_jacobi_diagonal(
    model: &Model,
    data: &PreparedData,
    state: &ForwardState,
    l2_rates: &[f64],
    damping: f64,
) -> Vec<f64> {
    let scale = 1.0 / data.weight_sum();
    let coefficients = (0..data.n_patches())
        .into_par_iter()
        .map(|patch| {
            if !state.unclipped[patch] {
                return 0.0;
            }
            let group = data.group_ids[patch];
            scale * data.weight(group) * state.workers[patch] / (state.mu[group] + MU_EPSILON)
        })
        .collect::<Vec<_>>();
    let mut diagonal = accumulate_signature_features(&model.layout, data, &coefficients, true);
    for (order_index, order) in model.layout.orders.iter().enumerate() {
        let end = order.offset + order.rows * model.layout.columns_per_row;
        for value in &mut diagonal[order.offset..end] {
            *value += 2.0 * l2_rates[order_index];
        }
    }
    for value in &mut diagonal {
        *value = (*value + damping).max(1e-8);
    }
    diagonal
}

fn add_ridge_gradient(
    layout: &ParameterLayout,
    vector: &[f64],
    l2_rates: &[f64],
    target: &mut [f64],
) {
    for (order_index, order) in layout.orders.iter().enumerate() {
        let end = order.offset + order.rows * layout.columns_per_row;
        for parameter in order.offset..end {
            target[parameter] += 2.0 * l2_rates[order_index] * vector[parameter];
        }
    }
}

pub fn heredity_multipliers(
    layout: &ParameterLayout,
    data: &PreparedData,
    reference: &[f64],
) -> Vec<Vec<f64>> {
    assert_eq!(reference.len(), layout.total);
    let mut result = Vec::with_capacity(layout.orders.len());
    result.push(vec![1.0; layout.orders[0].rows]);
    for order_index in 1..layout.orders.len() {
        let order = &layout.orders[order_index];
        let order_data = &data.orders[order_index];
        let mut multipliers = Vec::with_capacity(order.rows);
        for row in 0..order.rows {
            let mut minimum = f64::INFINITY;
            for parent_position in 0..order.order {
                let parent = order_data.parent_ids[row * order.order + parent_position];
                let base = layout.row_offset(order_index - 1, parent);
                let strength = reference[base..base + layout.columns_per_row]
                    .iter()
                    .map(|value| value * value)
                    .sum::<f64>()
                    / layout.columns_per_row as f64;
                minimum = minimum.min(strength);
            }
            multipliers.push((1e-3 / (minimum + 1e-8)).max(1.0));
        }
        result.push(multipliers);
    }
    result
}

pub fn proximal_step(
    layout: &ParameterLayout,
    data: &PreparedData,
    gradient_step: &[f64],
    step_size: f64,
    l1_rates: &[f64],
) -> Vec<f64> {
    assert_eq!(gradient_step.len(), layout.total);
    assert_eq!(l1_rates.len(), layout.orders.len());
    let multipliers = heredity_multipliers(layout, data, gradient_step);
    let mut result = gradient_step.to_vec();
    for (order_index, order) in layout.orders.iter().enumerate() {
        for (row, &multiplier) in multipliers[order_index].iter().enumerate().take(order.rows) {
            let threshold = step_size * l1_rates[order_index] * multiplier;
            let base = layout.row_offset(order_index, row);
            for value in &mut result[base..base + layout.columns_per_row] {
                *value = value.signum() * (value.abs() - threshold).max(0.0);
            }
        }
    }
    result
}

pub fn full_objective(
    model: &Model,
    data: &PreparedData,
    l1_rates: &[f64],
    l2_rates: &[f64],
) -> Result<f64> {
    validate_rates(model, l1_rates)?;
    let mut value = smooth_value(model, data, l2_rates)?;
    let multipliers = heredity_multipliers(&model.layout, data, &model.params);
    for (order_index, order) in model.layout.orders.iter().enumerate() {
        for (row, &multiplier) in multipliers[order_index].iter().enumerate().take(order.rows) {
            let base = model.layout.row_offset(order_index, row);
            value += l1_rates[order_index]
                * multiplier
                * model.params[base..base + model.layout.columns_per_row]
                    .iter()
                    .map(|x| x.abs())
                    .sum::<f64>();
        }
    }
    ensure!(value.is_finite(), "full objective is not finite");
    Ok(value)
}

fn validate_rates(model: &Model, rates: &[f64]) -> Result<()> {
    ensure!(
        rates.len() == model.layout.orders.len(),
        "penalty-rate length mismatch"
    );
    ensure!(
        rates.iter().all(|x| x.is_finite() && *x >= 0.0),
        "invalid penalty rate"
    );
    Ok(())
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HessianMode {
    Fisher,
    Observed,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum KrylovMethod {
    Pcg,
    Minres,
}

#[derive(Clone, Copy, Debug)]
pub struct KrylovConfig {
    pub rtol: f64,
    pub atol: f64,
    pub max_steps: usize,
}

#[derive(Clone, Debug)]
pub struct KrylovReport {
    pub solution: Vec<f64>,
    pub iterations: usize,
    pub residual_norm: f64,
    pub converged: bool,
    pub breakdown: bool,
}

pub type CgConfig = KrylovConfig;
pub type CgReport = KrylovReport;

pub fn preconditioned_conjugate_gradient(
    operator: impl Fn(&[f64]) -> Vec<f64>,
    right_hand_side: &[f64],
    initial: Option<&[f64]>,
    diagonal: &[f64],
    config: KrylovConfig,
) -> KrylovReport {
    let size = right_hand_side.len();
    assert_eq!(diagonal.len(), size);
    let mut solution = initial.map_or_else(|| vec![0.0; size], ToOwned::to_owned);
    let applied_initial = operator(&solution);
    let mut residual = right_hand_side
        .iter()
        .zip(applied_initial)
        .map(|(&rhs, applied)| rhs - applied)
        .collect::<Vec<_>>();
    let mut preconditioned = residual
        .iter()
        .zip(diagonal)
        .map(|(&value, &diagonal)| value / diagonal)
        .collect::<Vec<_>>();
    let mut direction = preconditioned.clone();
    let mut residual_inner = dot(&residual, &preconditioned);
    let threshold = config.atol + config.rtol * squared_norm(right_hand_side).sqrt();
    let mut residual_norm = squared_norm(&residual).sqrt();
    if residual_norm <= threshold {
        return KrylovReport {
            solution,
            iterations: 0,
            residual_norm,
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
        if !alpha.is_finite() {
            breakdown = true;
            break;
        }
        for index in 0..size {
            solution[index] += alpha * direction[index];
            residual[index] -= alpha * applied[index];
        }
        residual_norm = squared_norm(&residual).sqrt();
        iterations = step + 1;
        if !residual_norm.is_finite() {
            breakdown = true;
            break;
        }
        if residual_norm <= threshold {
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
        residual_norm,
        converged: !breakdown && residual_norm <= threshold,
        breakdown,
    }
}

pub fn conjugate_gradient(
    operator: impl Fn(&[f64]) -> Vec<f64>,
    right_hand_side: &[f64],
    config: KrylovConfig,
) -> KrylovReport {
    preconditioned_conjugate_gradient(
        operator,
        right_hand_side,
        None,
        &vec![1.0; right_hand_side.len()],
        config,
    )
}

pub fn minres(
    operator: impl Fn(&[f64]) -> Vec<f64>,
    right_hand_side: &[f64],
    initial: Option<&[f64]>,
    diagonal: &[f64],
    config: KrylovConfig,
) -> KrylovReport {
    let size = right_hand_side.len();
    assert_eq!(diagonal.len(), size);
    let mut solution = initial.map_or_else(|| vec![0.0; size], ToOwned::to_owned);
    let applied_initial = operator(&solution);
    let mut r1 = right_hand_side
        .iter()
        .zip(applied_initial)
        .map(|(&rhs, applied)| rhs - applied)
        .collect::<Vec<_>>();
    let mut y = r1
        .iter()
        .zip(diagonal)
        .map(|(&value, &diagonal)| value / diagonal)
        .collect::<Vec<_>>();
    let beta1_squared = dot(&r1, &y);
    let raw_threshold = config.atol + config.rtol * squared_norm(right_hand_side).sqrt();
    let initial_residual_norm = squared_norm(&r1).sqrt();
    if initial_residual_norm <= raw_threshold {
        return KrylovReport {
            solution,
            iterations: 0,
            residual_norm: initial_residual_norm,
            converged: true,
            breakdown: false,
        };
    }
    if !beta1_squared.is_finite() || beta1_squared <= 0.0 {
        return KrylovReport {
            solution,
            iterations: 0,
            residual_norm: initial_residual_norm,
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
    let threshold = config.atol + config.rtol * preconditioned_rhs_norm;
    let mut old_beta = 0.0;
    let mut beta = beta1;
    let mut dbar = 0.0;
    let mut epsln = 0.0;
    let mut phibar = beta1;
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

        let old_eps = epsln;
        let delta = cosine * dbar + sine * alpha;
        let gbar = sine * dbar - cosine * alpha;
        epsln = sine * beta;
        dbar = -cosine * beta;
        let gamma = gbar.hypot(beta).max(f64::EPSILON);
        cosine = gbar / gamma;
        sine = beta / gamma;
        let phi = cosine * phibar;
        phibar *= sine;

        let w1 = w2;
        w2 = w;
        w = (0..size)
            .map(|index| (v[index] - old_eps * w1[index] - delta * w2[index]) / gamma)
            .collect();
        for index in 0..size {
            solution[index] += phi * w[index];
        }
        iterations = iteration + 1;
        if phibar.abs() <= threshold {
            break;
        }
    }

    let applied = operator(&solution);
    let residual_norm = right_hand_side
        .iter()
        .zip(applied)
        .map(|(&rhs, applied)| {
            let residual = rhs - applied;
            residual * residual
        })
        .sum::<f64>()
        .sqrt();
    KrylovReport {
        solution,
        iterations,
        residual_norm,
        converged: !breakdown && residual_norm <= raw_threshold,
        breakdown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::synthetic_data;

    #[test]
    fn analytic_gradient_matches_central_difference() {
        let data = synthetic_data();
        let layout = ParameterLayout::new(&data).unwrap();
        let model = Model::random(layout, 7);
        let l2 = [0.005, 0.01, 0.02];
        let (_, gradient, _) = smooth_value_and_gradient(&model, &data, &l2).unwrap();
        let epsilon = 1e-6;
        for parameter in (0..model.params.len()).step_by(7) {
            let mut plus = model.clone();
            let mut minus = model.clone();
            plus.params[parameter] += epsilon;
            minus.params[parameter] -= epsilon;
            let numeric = (smooth_value(&plus, &data, &l2).unwrap()
                - smooth_value(&minus, &data, &l2).unwrap())
                / (2.0 * epsilon);
            assert!(
                (numeric - gradient[parameter]).abs() < 2e-5,
                "parameter {parameter}: numeric={numeric}, analytic={}",
                gradient[parameter]
            );
        }
    }

    #[test]
    fn sampling_weighted_ppml_gradient_matches_central_difference() {
        let mut data = synthetic_data();
        data.weights = Some(vec![1.0, 3.0, 0.5]);
        data.validate().unwrap();
        let layout = ParameterLayout::new(&data).unwrap();
        let model = Model::random(layout, 91);
        let l2 = [0.003, 0.007, 0.011];
        let (_, gradient, _) = smooth_value_and_gradient(&model, &data, &l2).unwrap();
        let epsilon = 1e-6;
        for parameter in (0..model.params.len()).step_by(11) {
            let mut plus = model.clone();
            let mut minus = model.clone();
            plus.params[parameter] += epsilon;
            minus.params[parameter] -= epsilon;
            let numeric = (smooth_value(&plus, &data, &l2).unwrap()
                - smooth_value(&minus, &data, &l2).unwrap())
                / (2.0 * epsilon);
            assert!((numeric - gradient[parameter]).abs() < 2e-5);
        }
    }

    #[test]
    fn signature_gradient_matches_patch_scatter_reference() {
        let data = synthetic_data();
        let layout = ParameterLayout::new(&data).unwrap();
        let coefficients = (0..data.n_patches())
            .map(|patch| (patch as f64 - 2.5) / 7.0)
            .collect::<Vec<_>>();
        let collapsed = accumulate_signature_features(&layout, &data, &coefficients, false);
        let mut reference = vec![0.0; layout.total];
        for (patch, &coefficient) in coefficients.iter().enumerate() {
            crate::model::accumulate_patch(&layout, &mut reference, &data, patch, coefficient);
        }
        for parameter in 0..layout.total {
            assert!(
                (collapsed[parameter] - reference[parameter]).abs() < 1e-12,
                "parameter {parameter}: collapsed={}, reference={}",
                collapsed[parameter],
                reference[parameter]
            );
        }
    }

    #[test]
    fn analytic_hvp_matches_gradient_difference() {
        let data = synthetic_data();
        let layout = ParameterLayout::new(&data).unwrap();
        let model = Model::random(layout, 11);
        let l2 = [0.005, 0.01, 0.02];
        let (_, _, state) = smooth_value_and_gradient(&model, &data, &l2).unwrap();
        let direction = (0..model.params.len())
            .map(|index| ((index * 17 % 23) as f64 - 11.0) / 17.0)
            .collect::<Vec<_>>();
        let analytic = smooth_hessian_vector_product(&model, &data, &state, &l2, &direction);
        let epsilon = 1e-5;
        let mut plus = model.clone();
        let mut minus = model.clone();
        for (index, &value) in direction.iter().enumerate() {
            plus.params[index] += epsilon * value;
            minus.params[index] -= epsilon * value;
        }
        let (_, grad_plus, _) = smooth_value_and_gradient(&plus, &data, &l2).unwrap();
        let (_, grad_minus, _) = smooth_value_and_gradient(&minus, &data, &l2).unwrap();
        for parameter in (0..model.params.len()).step_by(9) {
            let numeric = (grad_plus[parameter] - grad_minus[parameter]) / (2.0 * epsilon);
            assert!(
                (numeric - analytic[parameter]).abs() < 2e-5,
                "parameter {parameter}: numeric={numeric}, analytic={}",
                analytic[parameter]
            );
        }
    }

    #[test]
    fn cg_solves_spd_system() {
        let rhs = [1.0, 2.0];
        let report = conjugate_gradient(
            |x| vec![4.0 * x[0] + x[1], x[0] + 3.0 * x[1]],
            &rhs,
            CgConfig {
                rtol: 1e-12,
                atol: 1e-12,
                max_steps: 10,
            },
        );
        assert!(report.converged);
        assert!((report.solution[0] - 1.0 / 11.0).abs() < 1e-10);
        assert!((report.solution[1] - 7.0 / 11.0).abs() < 1e-10);
    }

    #[test]
    fn minres_solves_symmetric_indefinite_system() {
        let rhs = [1.0, 2.0];
        let report = minres(
            |x| vec![x[1], x[0]],
            &rhs,
            None,
            &[1.0, 1.0],
            KrylovConfig {
                rtol: 1e-12,
                atol: 1e-12,
                max_steps: 10,
            },
        );
        assert!(report.converged, "{report:?}");
        assert!((report.solution[0] - 2.0).abs() < 1e-10);
        assert!((report.solution[1] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn fisher_hvp_is_positive_semidefinite() {
        let data = synthetic_data();
        let model = Model::random(ParameterLayout::new(&data).unwrap(), 17);
        let state = model.forward(&data).unwrap();
        let direction = (0..model.params.len())
            .map(|index| ((index * 13 % 19) as f64 - 9.0) / 11.0)
            .collect::<Vec<_>>();
        let applied = fisher_hessian_vector_product(&model, &data, &state, &[0.0; 3], &direction);
        assert!(dot(&direction, &applied) >= -1e-9);
    }
}
