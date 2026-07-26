//! Cluster-robust sandwich inference, delta-method contrasts, and Wald tests.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Result, ensure};
use nalgebra::{DMatrix, DVector, SymmetricEigen};
use serde::{Deserialize, Serialize};
use statrs::distribution::{ChiSquared, ContinuousCDF};

use crate::family::{Family, FamilyKind};
use crate::glm::{ElasticNetPenalty, GlmData};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct VcovConfig {
    /// CR1 finite-sample correction, G/(G-1) * (N-1)/(N-K).
    pub small_sample_correction: bool,
    /// L1-zero coefficients below this threshold are excluded from the bread.
    pub active_threshold: f64,
    /// Include the ridge curvature in the bread. False gives QMLE inference.
    pub include_l2_in_bread: bool,
    /// Relative eigenvalue tolerance used by symmetric pseudoinverses.
    pub eigen_tolerance: f64,
}

impl Default for VcovConfig {
    fn default() -> Self {
        Self {
            small_sample_correction: true,
            active_threshold: 1e-9,
            include_l2_in_bread: false,
            eigen_tolerance: 1e-10,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClusterVcov {
    /// Row-major full-parameter covariance matrix.
    pub covariance: Vec<f64>,
    pub parameters: usize,
    pub active_indices: Vec<usize>,
    pub clusters: usize,
    pub observations: usize,
    pub bread_rank: usize,
    pub correction: f64,
}

impl ClusterVcov {
    pub fn variance(&self, parameter: usize) -> f64 {
        self.covariance[parameter * self.parameters + parameter]
    }

    pub fn standard_error(&self, parameter: usize) -> f64 {
        self.variance(parameter).max(0.0).sqrt()
    }
}

fn symmetric_pseudoinverse(matrix: &DMatrix<f64>, tolerance: f64) -> (DMatrix<f64>, usize) {
    let decomposition = SymmetricEigen::new(matrix.clone());
    let largest = decomposition
        .eigenvalues
        .iter()
        .map(|value| value.abs())
        .fold(0.0, f64::max);
    let cutoff = tolerance * largest.max(1.0);
    let mut inverse_values = DMatrix::zeros(matrix.nrows(), matrix.ncols());
    let mut rank = 0;
    for (index, &value) in decomposition.eigenvalues.iter().enumerate() {
        if value.abs() > cutoff {
            inverse_values[(index, index)] = 1.0 / value;
            rank += 1;
        }
    }
    let inverse =
        &decomposition.eigenvectors * inverse_values * decomposition.eigenvectors.transpose();
    (inverse, rank)
}

pub fn cluster_robust_vcov(
    coefficients: &[f64],
    family: FamilyKind,
    data: &GlmData,
    penalty: &ElasticNetPenalty,
    config: &VcovConfig,
) -> Result<ClusterVcov> {
    data.validate(family)?;
    penalty.validate(data.design.ncols)?;
    ensure!(
        coefficients.len() == data.design.ncols,
        "coefficient length mismatch"
    );
    ensure!(
        config.active_threshold >= 0.0,
        "active threshold cannot be negative"
    );
    ensure!(
        config.eigen_tolerance > 0.0,
        "eigen tolerance must be positive"
    );
    let cluster_ids = data
        .cluster_ids
        .as_ref()
        .cloned()
        .unwrap_or_else(|| (0..data.design.nrows as u64).collect());
    let labels = cluster_ids.iter().copied().collect::<BTreeSet<_>>();
    ensure!(
        labels.len() >= 2,
        "cluster-robust VCE needs at least two clusters"
    );
    let cluster_lookup = labels
        .iter()
        .copied()
        .enumerate()
        .map(|(index, label)| (label, index))
        .collect::<BTreeMap<_, _>>();

    let active_indices = coefficients
        .iter()
        .enumerate()
        .filter_map(|(parameter, &value)| {
            (penalty.l1[parameter] == 0.0 || value.abs() > config.active_threshold)
                .then_some(parameter)
        })
        .collect::<Vec<_>>();
    ensure!(
        !active_indices.is_empty(),
        "no active parameters for inference"
    );
    let mut active_position = vec![usize::MAX; data.design.ncols];
    for (position, &parameter) in active_indices.iter().enumerate() {
        active_position[parameter] = position;
    }

    let k = active_indices.len();
    let clusters = labels.len();
    let weight_sum = data.weight_sum();
    let mut bread = DMatrix::<f64>::zeros(k, k);
    let mut cluster_scores = DMatrix::<f64>::zeros(clusters, k);
    for row in 0..data.design.nrows {
        if data.weight(row) == 0.0 {
            continue;
        }
        let eta = data.design.row_dot(row, coefficients) + data.offset(row);
        let observation = family.observation(eta, data.y[row], data.trial(row));
        let bread_factor = data.weight(row) * observation.curvature / weight_sum;
        let score_factor = data.weight(row) * observation.score / weight_sum;
        let cluster = cluster_lookup[&cluster_ids[row]];
        let row_range = data.design.row_range(row);
        for left_index in row_range.clone() {
            let left_parameter = data.design.column_indices[left_index];
            let left = active_position[left_parameter];
            if left == usize::MAX {
                continue;
            }
            let left_value = data.design.values[left_index];
            cluster_scores[(cluster, left)] += score_factor * left_value;
            for right_index in row_range.clone() {
                let right_parameter = data.design.column_indices[right_index];
                let right = active_position[right_parameter];
                if right != usize::MAX {
                    bread[(left, right)] +=
                        bread_factor * left_value * data.design.values[right_index];
                }
            }
        }
    }
    if config.include_l2_in_bread {
        for (position, &parameter) in active_indices.iter().enumerate() {
            bread[(position, position)] += 2.0 * penalty.l2[parameter];
        }
    }
    let (bread_inverse, bread_rank) = symmetric_pseudoinverse(&bread, config.eigen_tolerance);
    let meat = cluster_scores.transpose() * cluster_scores;
    let positive_observations = (0..data.design.nrows)
        .filter(|&row| data.weight(row) > 0.0)
        .count();
    let correction = if config.small_sample_correction && clusters > 1 && positive_observations > k
    {
        clusters as f64 / (clusters - 1) as f64 * (positive_observations - 1) as f64
            / (positive_observations - k) as f64
    } else {
        1.0
    };
    let active_covariance = bread_inverse.clone() * meat * bread_inverse * correction;
    let parameters = data.design.ncols;
    let mut covariance = vec![0.0; parameters * parameters];
    for (left, &left_parameter) in active_indices.iter().enumerate() {
        for (right, &right_parameter) in active_indices.iter().enumerate() {
            covariance[left_parameter * parameters + right_parameter] =
                active_covariance[(left, right)];
        }
    }
    ensure!(
        covariance.iter().all(|value| value.is_finite()),
        "cluster covariance is not finite"
    );
    Ok(ClusterVcov {
        covariance,
        parameters,
        active_indices,
        clusters,
        observations: positive_observations,
        bread_rank,
        correction,
    })
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct DeltaMethodResult {
    pub variance: f64,
    pub standard_error: f64,
}

pub fn delta_method(jacobian: &[f64], vcov: &ClusterVcov) -> Result<DeltaMethodResult> {
    ensure!(
        jacobian.len() == vcov.parameters,
        "delta-method Jacobian length mismatch"
    );
    let mut variance = 0.0;
    for left in 0..vcov.parameters {
        for right in 0..vcov.parameters {
            variance +=
                jacobian[left] * vcov.covariance[left * vcov.parameters + right] * jacobian[right];
        }
    }
    ensure!(variance.is_finite(), "delta-method variance is not finite");
    let variance = variance.max(0.0);
    Ok(DeltaMethodResult {
        variance,
        standard_error: variance.sqrt(),
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WaldResult {
    pub statistic: f64,
    pub degrees_of_freedom: usize,
    pub p_value: f64,
    pub restriction_rank: usize,
}

/// Test `R beta = q`; `restriction` is row-major `[restrictions, parameters]`.
pub fn wald_test(
    coefficients: &[f64],
    vcov: &ClusterVcov,
    restriction: &[f64],
    restrictions: usize,
    null: Option<&[f64]>,
    eigen_tolerance: f64,
) -> Result<WaldResult> {
    ensure!(
        coefficients.len() == vcov.parameters,
        "coefficient length mismatch"
    );
    ensure!(restrictions > 0, "Wald test needs at least one restriction");
    ensure!(
        restriction.len() == restrictions * vcov.parameters,
        "restriction matrix shape mismatch"
    );
    let null = null.map_or_else(|| vec![0.0; restrictions], ToOwned::to_owned);
    ensure!(
        null.len() == restrictions,
        "Wald null-vector length mismatch"
    );
    let r = DMatrix::from_row_slice(restrictions, vcov.parameters, restriction);
    let beta = DVector::from_column_slice(coefficients);
    let null = DVector::from_column_slice(&null);
    let difference = &r * beta - null;
    let covariance = DMatrix::from_row_slice(vcov.parameters, vcov.parameters, &vcov.covariance);
    let restricted_covariance = &r * covariance * r.transpose();
    let (inverse, rank) = symmetric_pseudoinverse(&restricted_covariance, eigen_tolerance);
    ensure!(rank > 0, "Wald restriction covariance has zero rank");
    let statistic = (difference.transpose() * inverse * difference)[(0, 0)].max(0.0);
    let distribution = ChiSquared::new(rank as f64)?;
    Ok(WaldResult {
        statistic,
        degrees_of_freedom: rank,
        p_value: 1.0 - distribution.cdf(statistic),
        restriction_rank: rank,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glm::{GlmFistaConfig, SparseDesign, solve_glm_fista};

    #[test]
    fn clustered_delta_and_wald_are_finite() {
        let data = GlmData {
            design: SparseDesign::from_dense(
                vec![1.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, -1.2, 1.0, 0.2, 1.0, 1.3],
                6,
                2,
                Vec::new(),
                0.0,
            )
            .unwrap(),
            y: vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0],
            weights: None,
            frequency_weights: None,
            offsets: None,
            trials: None,
            cluster_ids: Some(vec![1, 1, 2, 2, 3, 3]),
        };
        let penalty = ElasticNetPenalty::broadcast(2, 0.0, 1e-4, false);
        let fit = solve_glm_fista(
            FamilyKind::Bernoulli,
            &data,
            &penalty,
            &GlmFistaConfig::default(),
            None,
        )
        .unwrap();
        let vcov = cluster_robust_vcov(
            &fit.model.coefficients,
            FamilyKind::Bernoulli,
            &data,
            &penalty,
            &VcovConfig::default(),
        )
        .unwrap();
        let delta = delta_method(&[0.0, 1.0], &vcov).unwrap();
        assert!(delta.standard_error.is_finite());
        let wald = wald_test(&fit.model.coefficients, &vcov, &[0.0, 1.0], 1, None, 1e-10).unwrap();
        assert!((0.0..=1.0).contains(&wald.p_value));
    }
}
