use anyhow::{Result, ensure};
use rayon::prelude::*;

use crate::data::PreparedData;
use crate::model::{ForwardState, MU_EPSILON, Precision, forward, nll, sparse_dot};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HessianMode {
    Fisher,
    Observed,
}

pub fn validate_penalties(data: &PreparedData, l1: &[f64], l2: &[f64]) -> Result<()> {
    ensure!(
        l1.len() == data.features() && l2.len() == data.features(),
        "penalty vector length mismatch"
    );
    ensure!(
        l1.iter()
            .chain(l2)
            .all(|value| value.is_finite() && *value >= 0.0),
        "penalty rates must be finite and nonnegative"
    );
    for feature in 0..data.features() {
        if data.feature_orders[feature] == -1 {
            ensure!(
                l1[feature] == 0.0 && l2[feature] == 0.0,
                "the intercept cannot be penalized"
            );
        }
    }
    Ok(())
}

pub fn objective(
    data: &PreparedData,
    coefficients: &[f64],
    l1: &[f64],
    l2: &[f64],
    precision: Precision,
) -> Result<f64> {
    validate_penalties(data, l1, l2)?;
    let state = forward(data, coefficients, precision)?;
    objective_from_state(data, coefficients, l1, l2, precision, &state)
}

pub fn smooth_objective_from_state(
    data: &PreparedData,
    coefficients: &[f64],
    l2: &[f64],
    precision: Precision,
    state: &ForwardState,
) -> f64 {
    match precision {
        Precision::F64 => {
            nll(data, state, precision)
                + coefficients
                    .iter()
                    .zip(l2)
                    .map(|(&coefficient, &rate)| rate * coefficient * coefficient)
                    .sum::<f64>()
        }
        Precision::F32 => {
            let ridge = coefficients
                .iter()
                .zip(l2)
                .fold(0.0f32, |value, (&coefficient, &rate)| {
                    value + rate as f32 * (coefficient as f32).powi(2)
                });
            nll(data, state, precision) + ridge as f64
        }
    }
}

pub fn objective_from_state(
    data: &PreparedData,
    coefficients: &[f64],
    l1: &[f64],
    l2: &[f64],
    precision: Precision,
    state: &ForwardState,
) -> Result<f64> {
    let smooth = smooth_objective_from_state(data, coefficients, l2, precision, state);
    let value = match precision {
        Precision::F64 => {
            smooth
                + coefficients
                    .iter()
                    .zip(l1)
                    .map(|(&coefficient, &rate)| rate * coefficient.abs())
                    .sum::<f64>()
        }
        Precision::F32 => {
            let lasso = coefficients
                .iter()
                .zip(l1)
                .fold(0.0f32, |value, (&coefficient, &rate)| {
                    value + rate as f32 * (coefficient as f32).abs()
                });
            smooth + lasso as f64
        }
    };
    ensure!(value.is_finite(), "objective is not finite");
    Ok(value)
}

fn membership_derivatives(
    data: &PreparedData,
    state: &ForwardState,
    precision: Precision,
    normalized: bool,
) -> Vec<f64> {
    let scale = if normalized {
        data.weight_sum().recip()
    } else {
        1.0
    };
    (0..data.memberships())
        .into_par_iter()
        .map(|membership| {
            if !state.unclipped[membership] {
                return 0.0;
            }
            let group = data.membership_groups[membership];
            match precision {
                Precision::F64 => {
                    scale
                        * data.weights[group]
                        * (1.0 - data.outcomes[group] / (state.groups[group] + MU_EPSILON))
                        * state.memberships[membership]
                }
                Precision::F32 => {
                    ((scale as f32)
                        * data.weights[group] as f32
                        * (1.0
                            - data.outcomes[group] as f32
                                / (state.groups[group] as f32 + MU_EPSILON as f32))
                        * state.memberships[membership] as f32) as f64
                }
            }
        })
        .collect()
}

pub fn segmented_gradient(
    data: &PreparedData,
    membership_coefficients: &[f64],
    precision: Precision,
) -> Vec<f64> {
    debug_assert_eq!(membership_coefficients.len(), data.memberships());
    (0..data.features())
        .into_par_iter()
        .map(|feature| {
            let start = data.reverse_offsets[feature];
            let end = data.reverse_offsets[feature + 1];
            match precision {
                Precision::F64 => (start..end)
                    .map(|entry| {
                        membership_coefficients[data.reverse_memberships[entry]]
                            * data.reverse_values[entry]
                    })
                    .sum(),
                Precision::F32 => (start..end).fold(0.0f32, |value, entry| {
                    value
                        + membership_coefficients[data.reverse_memberships[entry]] as f32
                            * data.reverse_values[entry] as f32
                }) as f64,
            }
        })
        .collect()
}

pub fn smooth_value_and_gradient(
    data: &PreparedData,
    coefficients: &[f64],
    l2: &[f64],
    precision: Precision,
) -> Result<(f64, Vec<f64>, ForwardState)> {
    let state = forward(data, coefficients, precision)?;
    let value = smooth_objective_from_state(data, coefficients, l2, precision, &state);
    let derivatives = membership_derivatives(data, &state, precision, true);
    let mut gradient = segmented_gradient(data, &derivatives, precision);
    for feature in 0..data.features() {
        gradient[feature] += match precision {
            Precision::F64 => 2.0 * l2[feature] * coefficients[feature],
            Precision::F32 => (2.0f32 * l2[feature] as f32 * coefficients[feature] as f32) as f64,
        };
    }
    ensure!(
        gradient.iter().all(|value| value.is_finite()),
        "gradient contains NaN or infinity"
    );
    Ok((value, gradient, state))
}

pub fn mean_nll_gradient(
    data: &PreparedData,
    state: &ForwardState,
    precision: Precision,
) -> Vec<f64> {
    segmented_gradient(
        data,
        &membership_derivatives(data, state, precision, true),
        precision,
    )
}

pub fn weighted_group_gradient(
    data: &PreparedData,
    state: &ForwardState,
    group_multipliers: &[f64],
    precision: Precision,
) -> Vec<f64> {
    debug_assert_eq!(group_multipliers.len(), data.num_groups);
    let mut derivatives = membership_derivatives(data, state, precision, false);
    for membership in 0..data.memberships() {
        derivatives[membership] *= group_multipliers[data.membership_groups[membership]];
    }
    segmented_gradient(data, &derivatives, precision)
}

fn directions(
    data: &PreparedData,
    state: &ForwardState,
    vector: &[f64],
    precision: Precision,
) -> (Vec<f64>, Vec<f64>) {
    let membership = (0..data.memberships())
        .into_par_iter()
        .map(|row| {
            if !state.unclipped[row] {
                0.0
            } else {
                match precision {
                    Precision::F64 => sparse_dot(data, vector, row),
                    Precision::F32 => {
                        let mut result = 0.0f32;
                        for entry in data.row_offsets[row]..data.row_offsets[row + 1] {
                            result += vector[data.feature_indices[entry]] as f32
                                * data.feature_values[entry] as f32;
                        }
                        result as f64
                    }
                }
            }
        })
        .collect::<Vec<_>>();
    let groups = (0..data.num_groups)
        .into_par_iter()
        .map(|group| match precision {
            Precision::F64 => (data.group_offsets[group]..data.group_offsets[group + 1])
                .map(|row| state.memberships[row] * membership[row])
                .sum::<f64>(),
            Precision::F32 => (data.group_offsets[group]..data.group_offsets[group + 1])
                .fold(0.0f32, |value, row| {
                    value + state.memberships[row] as f32 * membership[row] as f32
                }) as f64,
        })
        .collect();
    (membership, groups)
}

pub fn hessian_vector_product(
    data: &PreparedData,
    state: &ForwardState,
    l2: &[f64],
    vector: &[f64],
    precision: Precision,
    mode: HessianMode,
) -> Vec<f64> {
    let (membership_direction, group_direction) = directions(data, state, vector, precision);
    let scale = data.weight_sum().recip();
    let membership_coefficients = (0..data.memberships())
        .into_par_iter()
        .map(|membership| {
            if !state.unclipped[membership] {
                return 0.0;
            }
            let group = data.membership_groups[membership];
            let denominator = state.groups[group] + MU_EPSILON;
            let coefficient = match mode {
                HessianMode::Fisher => {
                    state.memberships[membership] * group_direction[group] / denominator
                }
                HessianMode::Observed => {
                    let first = 1.0 - data.outcomes[group] / denominator;
                    let first_direction =
                        data.outcomes[group] * group_direction[group] / denominator.powi(2);
                    state.memberships[membership]
                        * (first * membership_direction[membership] + first_direction)
                }
            };
            match precision {
                Precision::F64 => scale * data.weights[group] * coefficient,
                Precision::F32 => {
                    (scale as f32 * data.weights[group] as f32 * coefficient as f32) as f64
                }
            }
        })
        .collect::<Vec<_>>();
    let mut result = segmented_gradient(data, &membership_coefficients, precision);
    for feature in 0..data.features() {
        result[feature] += match precision {
            Precision::F64 => 2.0 * l2[feature] * vector[feature],
            Precision::F32 => (2.0f32 * l2[feature] as f32 * vector[feature] as f32) as f64,
        };
    }
    result
}

pub fn fisher_diagonal(
    data: &PreparedData,
    state: &ForwardState,
    l2: &[f64],
    damping: f64,
) -> Vec<f64> {
    let scale = data.weight_sum().recip();
    (0..data.features())
        .into_par_iter()
        .map(|feature| {
            let start = data.reverse_offsets[feature];
            let end = data.reverse_offsets[feature + 1];
            let mut current_group = usize::MAX;
            let mut group_direction = 0.0;
            let mut total = 0.0;
            let flush = |group: usize, direction: f64| {
                if group == usize::MAX {
                    0.0
                } else {
                    scale * data.weights[group] * direction * direction
                        / (state.groups[group] + MU_EPSILON)
                }
            };
            for entry in start..end {
                let membership = data.reverse_memberships[entry];
                if !state.unclipped[membership] {
                    continue;
                }
                let group = data.membership_groups[membership];
                if group != current_group {
                    total += flush(current_group, group_direction);
                    current_group = group;
                    group_direction = 0.0;
                }
                group_direction += state.memberships[membership] * data.reverse_values[entry];
            }
            total += flush(current_group, group_direction);
            (total + 2.0 * l2[feature] + damping).max(1e-10)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::tiny_data;

    #[test]
    fn gradient_matches_finite_difference() {
        let data = tiny_data();
        let coefficients = vec![0.2, -0.1];
        let l1 = vec![0.0, 0.02];
        let l2 = vec![0.0, 0.01];
        let (_, gradient, _) =
            smooth_value_and_gradient(&data, &coefficients, &l2, Precision::F64).unwrap();
        let epsilon = 1e-6;
        for feature in 0..coefficients.len() {
            let mut plus = coefficients.clone();
            let mut minus = coefficients.clone();
            plus[feature] += epsilon;
            minus[feature] -= epsilon;
            let numeric = (objective(&data, &plus, &l1, &l2, Precision::F64).unwrap()
                - objective(&data, &minus, &l1, &l2, Precision::F64).unwrap())
                / (2.0 * epsilon);
            let expected = gradient[feature] + l1[feature] * coefficients[feature].signum();
            assert!((numeric - expected).abs() < 2e-6, "{numeric} != {expected}");
        }
    }

    #[test]
    fn fisher_hvp_matches_gradient_direction() {
        let data = tiny_data();
        let coefficients = vec![0.2, -0.1];
        let direction = vec![0.4, 0.7];
        let l2 = vec![0.0, 0.01];
        let (_, _, state) =
            smooth_value_and_gradient(&data, &coefficients, &l2, Precision::F64).unwrap();
        let hvp = hessian_vector_product(
            &data,
            &state,
            &l2,
            &direction,
            Precision::F64,
            HessianMode::Observed,
        );
        let epsilon = 1e-6;
        let plus = coefficients
            .iter()
            .zip(&direction)
            .map(|(coefficient, value)| coefficient + epsilon * value)
            .collect::<Vec<_>>();
        let minus = coefficients
            .iter()
            .zip(&direction)
            .map(|(coefficient, value)| coefficient - epsilon * value)
            .collect::<Vec<_>>();
        let (_, plus_gradient, _) =
            smooth_value_and_gradient(&data, &plus, &l2, Precision::F64).unwrap();
        let (_, minus_gradient, _) =
            smooth_value_and_gradient(&data, &minus, &l2, Precision::F64).unwrap();
        for feature in 0..hvp.len() {
            let numeric = (plus_gradient[feature] - minus_gradient[feature]) / (2.0 * epsilon);
            assert!((numeric - hvp[feature]).abs() < 2e-5);
        }
    }
}
