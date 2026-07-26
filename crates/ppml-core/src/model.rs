use anyhow::{Result, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::data::PreparedData;

pub const MU_EPSILON: f64 = 1e-7;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    F64,
    F32,
}

#[derive(Clone, Debug)]
pub struct ForwardState {
    pub eta: Vec<f64>,
    pub unclipped: Vec<bool>,
    pub memberships: Vec<f64>,
    pub groups: Vec<f64>,
}

pub fn sparse_dot(data: &PreparedData, coefficients: &[f64], membership: usize) -> f64 {
    let start = data.row_offsets[membership];
    let end = data.row_offsets[membership + 1];
    data.feature_indices[start..end]
        .iter()
        .zip(&data.feature_values[start..end])
        .map(|(&feature, &value)| coefficients[feature] * value)
        .sum()
}

fn sparse_dot_f32(data: &PreparedData, coefficients: &[f64], membership: usize) -> f32 {
    let start = data.row_offsets[membership];
    let end = data.row_offsets[membership + 1];
    let mut result = 0.0f32;
    for entry in start..end {
        result +=
            coefficients[data.feature_indices[entry]] as f32 * data.feature_values[entry] as f32;
    }
    result
}

pub fn forward(
    data: &PreparedData,
    coefficients: &[f64],
    precision: Precision,
) -> Result<ForwardState> {
    ensure!(
        coefficients.len() == data.features(),
        "coefficient length mismatch"
    );
    ensure!(
        coefficients.iter().all(|value| value.is_finite()),
        "coefficients contain NaN or infinity"
    );

    let evaluated = (0..data.memberships())
        .into_par_iter()
        .map(|membership| {
            let group = data.membership_groups[membership];
            match precision {
                Precision::F64 => {
                    let raw = data.offsets[group] + sparse_dot(data, coefficients, membership);
                    let active = raw < data.predictor_clip;
                    let eta = raw.min(data.predictor_clip);
                    let prediction = data.exposure[membership] * eta.exp();
                    (eta, active, prediction)
                }
                Precision::F32 => {
                    let raw =
                        data.offsets[group] as f32 + sparse_dot_f32(data, coefficients, membership);
                    let clip = data.predictor_clip as f32;
                    let active = raw < clip;
                    let eta = raw.min(clip);
                    let prediction = data.exposure[membership] as f32 * eta.exp();
                    (eta as f64, active, prediction as f64)
                }
            }
        })
        .collect::<Vec<_>>();

    ensure!(
        evaluated
            .iter()
            .all(|(eta, _, prediction)| eta.is_finite() && prediction.is_finite()),
        "forward prediction produced NaN or infinity"
    );
    let eta = evaluated.iter().map(|value| value.0).collect::<Vec<_>>();
    let unclipped = evaluated.iter().map(|value| value.1).collect::<Vec<_>>();
    let memberships = evaluated.iter().map(|value| value.2).collect::<Vec<_>>();
    let groups: Vec<f64> = match precision {
        Precision::F64 => (0..data.num_groups)
            .into_par_iter()
            .map(|group| {
                memberships[data.group_offsets[group]..data.group_offsets[group + 1]]
                    .iter()
                    .sum::<f64>()
            })
            .collect(),
        Precision::F32 => (0..data.num_groups)
            .into_par_iter()
            .map(|group| {
                memberships[data.group_offsets[group]..data.group_offsets[group + 1]]
                    .iter()
                    .fold(0.0f32, |total, &value| total + value as f32) as f64
            })
            .collect(),
    };
    ensure!(
        groups
            .iter()
            .all(|prediction| prediction.is_finite() && *prediction >= 0.0),
        "group predictions contain NaN or infinity"
    );
    Ok(ForwardState {
        eta,
        unclipped,
        memberships,
        groups,
    })
}

pub fn nll(data: &PreparedData, state: &ForwardState, precision: Precision) -> f64 {
    match precision {
        Precision::F64 => {
            state
                .groups
                .iter()
                .zip(&data.outcomes)
                .zip(&data.weights)
                .map(|((&mu, &outcome), &weight)| weight * (mu - outcome * (mu + MU_EPSILON).ln()))
                .sum::<f64>()
                / data.weight_sum()
        }
        Precision::F32 => {
            let mut value = 0.0f32;
            for group in 0..data.num_groups {
                let mu = state.groups[group] as f32;
                let outcome = data.outcomes[group] as f32;
                value +=
                    data.weights[group] as f32 * (mu - outcome * (mu + MU_EPSILON as f32).ln());
            }
            (value / data.weight_sum() as f32) as f64
        }
    }
}

pub fn predictions(
    data: &PreparedData,
    coefficients: &[f64],
    precision: Precision,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let state = forward(data, coefficients, precision)?;
    Ok((state.groups, state.memberships))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::tiny_data;

    #[test]
    fn group_prediction_is_segmented_membership_sum() {
        let data = tiny_data();
        let state = forward(&data, &[0.2, -0.1], Precision::F64).unwrap();
        for group in 0..data.num_groups {
            let expected = state.memberships
                [data.group_offsets[group]..data.group_offsets[group + 1]]
                .iter()
                .sum::<f64>();
            assert!((state.groups[group] - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn f32_forward_tracks_f64() {
        let data = tiny_data();
        let f64_state = forward(&data, &[0.2, -0.1], Precision::F64).unwrap();
        let f32_state = forward(&data, &[0.2, -0.1], Precision::F32).unwrap();
        for (left, right) in f64_state.groups.iter().zip(f32_state.groups) {
            assert!((left - right).abs() < 2e-5);
        }
    }
}
