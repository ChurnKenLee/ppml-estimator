use anyhow::{Result, ensure};

use crate::data::PreparedData;
use crate::model::{ForwardState, Model, ParameterLayout, accumulate_patch, patch_dot};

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
        .map(|(&mu, &y)| mu - y * (mu + MU_EPSILON).ln())
        .sum::<f64>()
        / data.num_groups as f64;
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
    let scale = 1.0 / data.num_groups as f64;
    let mut gradient = vec![0.0; model.layout.total];
    for patch in 0..data.n_patches() {
        if !state.unclipped[patch] {
            continue;
        }
        let group = data.group_ids[patch];
        let derivative = 1.0 - data.y[group] / (state.mu[group] + MU_EPSILON);
        accumulate_patch(
            &model.layout,
            &mut gradient,
            data,
            patch,
            scale * derivative * state.workers[patch],
        );
    }
    gradient
}

pub fn weighted_group_nll_gradient(
    model: &Model,
    data: &PreparedData,
    state: &ForwardState,
    group_weights: &[f64],
) -> Vec<f64> {
    assert_eq!(group_weights.len(), data.num_groups);
    let mut gradient = vec![0.0; model.layout.total];
    for patch in 0..data.n_patches() {
        if !state.unclipped[patch] {
            continue;
        }
        let group = data.group_ids[patch];
        let derivative = 1.0 - data.y[group] / (state.mu[group] + MU_EPSILON);
        accumulate_patch(
            &model.layout,
            &mut gradient,
            data,
            patch,
            group_weights[group] * derivative * state.workers[patch],
        );
    }
    gradient
}

pub fn smooth_hessian_vector_product(
    model: &Model,
    data: &PreparedData,
    state: &ForwardState,
    l2_rates: &[f64],
    vector: &[f64],
) -> Vec<f64> {
    assert_eq!(vector.len(), model.layout.total);
    let mut patch_direction = vec![0.0; data.n_patches()];
    let mut mu_direction = vec![0.0; data.num_groups];
    for (patch, direction_slot) in patch_direction.iter_mut().enumerate() {
        if state.unclipped[patch] {
            let direction = patch_dot(&model.layout, vector, data, patch);
            *direction_slot = direction;
            mu_direction[data.group_ids[patch]] += state.workers[patch] * direction;
        }
    }

    let mut result = vec![0.0; model.layout.total];
    let scale = 1.0 / data.num_groups as f64;
    for (patch, &direction) in patch_direction.iter().enumerate() {
        if !state.unclipped[patch] {
            continue;
        }
        let group = data.group_ids[patch];
        let denominator = state.mu[group] + MU_EPSILON;
        let first = 1.0 - data.y[group] / denominator;
        let first_direction = data.y[group] * mu_direction[group] / (denominator * denominator);
        let coefficient = scale * state.workers[patch] * (first * direction + first_direction);
        accumulate_patch(&model.layout, &mut result, data, patch, coefficient);
    }
    add_ridge_gradient(&model.layout, vector, l2_rates, &mut result);
    result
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

#[derive(Clone, Copy, Debug)]
pub struct CgConfig {
    pub rtol: f64,
    pub atol: f64,
    pub max_steps: usize,
}

#[derive(Clone, Debug)]
pub struct CgReport {
    pub solution: Vec<f64>,
    pub iterations: usize,
    pub residual_norm: f64,
    pub converged: bool,
    pub breakdown: bool,
}

pub fn conjugate_gradient(
    operator: impl Fn(&[f64]) -> Vec<f64>,
    right_hand_side: &[f64],
    config: CgConfig,
) -> CgReport {
    let size = right_hand_side.len();
    let mut solution = vec![0.0; size];
    let mut residual = right_hand_side.to_vec();
    let mut direction = residual.clone();
    let mut residual_squared = squared_norm(&residual);
    let threshold = config.atol + config.rtol * squared_norm(right_hand_side).sqrt();
    if residual_squared.sqrt() <= threshold {
        return CgReport {
            solution,
            iterations: 0,
            residual_norm: residual_squared.sqrt(),
            converged: true,
            breakdown: false,
        };
    }

    let mut iterations = 0;
    let mut breakdown = false;
    for step in 0..config.max_steps {
        let applied = operator(&direction);
        let denominator = dot(&direction, &applied);
        if !denominator.is_finite() || denominator.abs() <= f64::EPSILON {
            breakdown = true;
            break;
        }
        let alpha = residual_squared / denominator;
        if !alpha.is_finite() {
            breakdown = true;
            break;
        }
        for index in 0..size {
            solution[index] += alpha * direction[index];
            residual[index] -= alpha * applied[index];
        }
        let next_squared = squared_norm(&residual);
        iterations = step + 1;
        if !next_squared.is_finite() {
            breakdown = true;
            break;
        }
        if next_squared.sqrt() <= threshold {
            residual_squared = next_squared;
            break;
        }
        let beta = next_squared / residual_squared;
        for index in 0..size {
            direction[index] = residual[index] + beta * direction[index];
        }
        residual_squared = next_squared;
    }
    CgReport {
        solution,
        iterations,
        residual_norm: residual_squared.sqrt(),
        converged: !breakdown && residual_squared.sqrt() <= threshold,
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
}
