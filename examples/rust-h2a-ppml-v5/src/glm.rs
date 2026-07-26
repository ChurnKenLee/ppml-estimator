//! Sparse, weighted canonical-link GLMs with elastic-net FISTA optimization.

use std::collections::BTreeSet;

use anyhow::{Result, bail, ensure};
use nalgebra::{DMatrix, DVector, SymmetricEigen};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::admm::{AdmmConfig, AdmmState, SolverMethod};
use crate::family::{Family, FamilyKind};
use crate::math::{KrylovConfig, preconditioned_conjugate_gradient};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SparseDesign {
    pub nrows: usize,
    pub ncols: usize,
    pub row_ptr: Vec<usize>,
    pub column_indices: Vec<usize>,
    pub values: Vec<f64>,
    #[serde(default)]
    pub column_names: Vec<String>,
}

impl SparseDesign {
    pub fn new(
        nrows: usize,
        ncols: usize,
        row_ptr: Vec<usize>,
        column_indices: Vec<usize>,
        values: Vec<f64>,
        column_names: Vec<String>,
    ) -> Result<Self> {
        let design = Self {
            nrows,
            ncols,
            row_ptr,
            column_indices,
            values,
            column_names,
        };
        design.validate()?;
        Ok(design)
    }

    pub fn from_dense(
        values: Vec<f64>,
        nrows: usize,
        ncols: usize,
        column_names: Vec<String>,
        zero_tolerance: f64,
    ) -> Result<Self> {
        ensure!(
            values.len() == nrows * ncols,
            "dense design has the wrong shape"
        );
        ensure!(zero_tolerance >= 0.0, "zero tolerance cannot be negative");
        let mut row_ptr = Vec::with_capacity(nrows + 1);
        let mut column_indices = Vec::new();
        let mut sparse_values = Vec::new();
        row_ptr.push(0);
        for row in 0..nrows {
            for column in 0..ncols {
                let value = values[row * ncols + column];
                ensure!(value.is_finite(), "design contains a non-finite value");
                if value.abs() > zero_tolerance {
                    column_indices.push(column);
                    sparse_values.push(value);
                }
            }
            row_ptr.push(column_indices.len());
        }
        Self::new(
            nrows,
            ncols,
            row_ptr,
            column_indices,
            sparse_values,
            column_names,
        )
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.nrows > 0, "design has no rows");
        ensure!(self.ncols > 0, "design has no columns");
        ensure!(
            self.row_ptr.len() == self.nrows + 1
                && self.row_ptr.first() == Some(&0)
                && self.row_ptr.last() == Some(&self.values.len()),
            "invalid CSR row pointers"
        );
        ensure!(
            self.column_indices.len() == self.values.len(),
            "CSR index/value length mismatch"
        );
        ensure!(
            self.column_indices
                .iter()
                .all(|&column| column < self.ncols),
            "CSR column index out of bounds"
        );
        ensure!(
            self.values.iter().all(|value| value.is_finite()),
            "design contains a non-finite value"
        );
        ensure!(
            self.column_names.is_empty() || self.column_names.len() == self.ncols,
            "column-name length mismatch"
        );
        for row in 0..self.nrows {
            let range = self.row_range(row);
            ensure!(
                self.column_indices[range]
                    .windows(2)
                    .all(|pair| pair[0] < pair[1]),
                "CSR columns must be strictly increasing within a row"
            );
        }
        Ok(())
    }

    #[inline]
    pub fn row_range(&self, row: usize) -> std::ops::Range<usize> {
        self.row_ptr[row]..self.row_ptr[row + 1]
    }

    #[inline]
    pub fn row_dot(&self, row: usize, coefficients: &[f64]) -> f64 {
        debug_assert_eq!(coefficients.len(), self.ncols);
        self.row_range(row)
            .map(|position| self.values[position] * coefficients[self.column_indices[position]])
            .sum()
    }

    pub fn dense_row(&self, row: usize) -> Vec<f64> {
        let mut output = vec![0.0; self.ncols];
        for position in self.row_range(row) {
            output[self.column_indices[position]] = self.values[position];
        }
        output
    }

    pub fn subset_rows(&self, rows: &[usize]) -> Result<Self> {
        ensure!(
            rows.iter().all(|&row| row < self.nrows),
            "row subset is out of bounds"
        );
        let mut row_ptr = Vec::with_capacity(rows.len() + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        for &row in rows {
            let range = self.row_range(row);
            indices.extend_from_slice(&self.column_indices[range.clone()]);
            values.extend_from_slice(&self.values[range]);
            row_ptr.push(indices.len());
        }
        Self::new(
            rows.len(),
            self.ncols,
            row_ptr,
            indices,
            values,
            self.column_names.clone(),
        )
    }

    pub fn first_columns(&self, ncols: usize) -> Result<Self> {
        ensure!(
            ncols > 0 && ncols <= self.ncols,
            "column subset is out of bounds"
        );
        let mut row_ptr = Vec::with_capacity(self.nrows + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        for row in 0..self.nrows {
            for position in self.row_range(row) {
                if self.column_indices[position] < ncols {
                    indices.push(self.column_indices[position]);
                    values.push(self.values[position]);
                }
            }
            row_ptr.push(indices.len());
        }
        Self::new(
            self.nrows,
            ncols,
            row_ptr,
            indices,
            values,
            self.column_names[..ncols].to_vec(),
        )
    }

    pub fn select_columns(&self, columns: &[usize]) -> Result<Self> {
        ensure!(!columns.is_empty(), "column subset is empty");
        ensure!(
            columns.windows(2).all(|pair| pair[0] < pair[1])
                && columns.iter().all(|&column| column < self.ncols),
            "column subset must be sorted, unique, and in bounds"
        );
        let mut remap = vec![usize::MAX; self.ncols];
        for (new, &old) in columns.iter().enumerate() {
            remap[old] = new;
        }
        let mut row_ptr = Vec::with_capacity(self.nrows + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        for row in 0..self.nrows {
            for position in self.row_range(row) {
                let mapped = remap[self.column_indices[position]];
                if mapped != usize::MAX {
                    indices.push(mapped);
                    values.push(self.values[position]);
                }
            }
            row_ptr.push(indices.len());
        }
        Self::new(
            self.nrows,
            columns.len(),
            row_ptr,
            indices,
            values,
            columns
                .iter()
                .map(|&column| self.column_names[column].clone())
                .collect(),
        )
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GlmData {
    pub design: SparseDesign,
    pub y: Vec<f64>,
    /// Unequal-probability or analytic weights.
    #[serde(default)]
    pub weights: Option<Vec<f64>>,
    /// Replicate/frequency weights. If both kinds are present, they are multiplied.
    #[serde(default)]
    pub frequency_weights: Option<Vec<f64>>,
    /// Known additive index offsets, such as log exposure in a Poisson model.
    #[serde(default)]
    pub offsets: Option<Vec<f64>>,
    /// Binomial trial totals. Ignored for the other scalar families.
    #[serde(default)]
    pub trials: Option<Vec<f64>>,
    /// Cluster identifiers used by sandwich inference.
    #[serde(default)]
    pub cluster_ids: Option<Vec<u64>>,
}

impl GlmData {
    pub fn validate(&self, family: FamilyKind) -> Result<()> {
        self.design.validate()?;
        ensure!(
            family.is_scalar(),
            "multinomial data require the multinomial solver"
        );
        let n = self.design.nrows;
        ensure!(self.y.len() == n, "response length mismatch");
        for values in [
            self.weights.as_ref(),
            self.frequency_weights.as_ref(),
            self.offsets.as_ref(),
            self.trials.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            ensure!(values.len() == n, "observation array length mismatch");
        }
        if let Some(ids) = &self.cluster_ids {
            ensure!(ids.len() == n, "cluster ID length mismatch");
        }
        ensure!(
            self.offsets
                .as_ref()
                .is_none_or(|values| values.iter().all(|value| value.is_finite())),
            "offset contains a non-finite value"
        );
        for row in 0..n {
            let weight = self.weight(row);
            ensure!(
                weight.is_finite() && weight >= 0.0,
                "weights must be finite and nonnegative"
            );
            family.validate_response(self.y[row], self.trial(row))?;
        }
        ensure!(self.weight_sum() > 0.0, "all observation weights are zero");
        Ok(())
    }

    #[inline]
    pub fn weight(&self, row: usize) -> f64 {
        self.weights.as_ref().map_or(1.0, |values| values[row])
            * self
                .frequency_weights
                .as_ref()
                .map_or(1.0, |values| values[row])
    }

    pub fn weight_sum(&self) -> f64 {
        (0..self.design.nrows).map(|row| self.weight(row)).sum()
    }

    #[inline]
    pub fn offset(&self, row: usize) -> f64 {
        self.offsets.as_ref().map_or(0.0, |values| values[row])
    }

    #[inline]
    pub fn trial(&self, row: usize) -> f64 {
        self.trials.as_ref().map_or(1.0, |values| values[row])
    }

    pub fn subset_rows(&self, rows: &[usize]) -> Result<Self> {
        let take = |values: &Option<Vec<f64>>| {
            values
                .as_ref()
                .map(|values| rows.iter().map(|&row| values[row]).collect())
        };
        Ok(Self {
            design: self.design.subset_rows(rows)?,
            y: rows.iter().map(|&row| self.y[row]).collect(),
            weights: take(&self.weights),
            frequency_weights: take(&self.frequency_weights),
            offsets: take(&self.offsets),
            trials: take(&self.trials),
            cluster_ids: self
                .cluster_ids
                .as_ref()
                .map(|ids| rows.iter().map(|&row| ids[row]).collect()),
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ElasticNetPenalty {
    pub l1: Vec<f64>,
    pub l2: Vec<f64>,
}

impl ElasticNetPenalty {
    pub fn zeros(parameters: usize) -> Self {
        Self {
            l1: vec![0.0; parameters],
            l2: vec![0.0; parameters],
        }
    }

    pub fn broadcast(parameters: usize, l1: f64, l2: f64, penalize_intercept: bool) -> Self {
        let mut output = Self {
            l1: vec![l1; parameters],
            l2: vec![l2; parameters],
        };
        if !penalize_intercept && parameters > 0 {
            output.l1[0] = 0.0;
            output.l2[0] = 0.0;
        }
        output
    }

    pub fn validate(&self, parameters: usize) -> Result<()> {
        ensure!(
            self.l1.len() == parameters && self.l2.len() == parameters,
            "penalty length mismatch"
        );
        ensure!(
            self.l1
                .iter()
                .chain(&self.l2)
                .all(|value| value.is_finite() && *value >= 0.0),
            "penalties must be finite and nonnegative"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct GlmFistaConfig {
    pub max_iterations: usize,
    pub tolerance: f64,
    pub initial_lipschitz: f64,
    pub backtracking_multiplier: f64,
    pub max_backtracking_steps: usize,
    pub lipschitz_decay: f64,
    pub adaptive_restart: bool,
    /// Semismooth Newton-PCG polishing steps after FISTA when L1 is zero.
    pub newton_polish_steps: usize,
    pub newton_cg_steps: usize,
    pub newton_damping: f64,
}

impl Default for GlmFistaConfig {
    fn default() -> Self {
        Self {
            max_iterations: 2_000,
            tolerance: 1e-8,
            initial_lipschitz: 1.0,
            backtracking_multiplier: 2.0,
            max_backtracking_steps: 50,
            lipschitz_decay: 0.9,
            adaptive_restart: true,
            newton_polish_steps: 12,
            newton_cg_steps: 200,
            newton_damping: 1e-6,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GlmModel {
    pub family: FamilyKind,
    pub coefficients: Vec<f64>,
}

impl GlmModel {
    pub fn linear_predictors(&self, data: &GlmData) -> Result<Vec<f64>> {
        data.validate(self.family)?;
        ensure!(
            self.coefficients.len() == data.design.ncols,
            "coefficient length mismatch"
        );
        Ok((0..data.design.nrows)
            .into_par_iter()
            .map(|row| data.design.row_dot(row, &self.coefficients) + data.offset(row))
            .collect())
    }

    pub fn predict(&self, data: &GlmData) -> Result<Vec<f64>> {
        let indices = self.linear_predictors(data)?;
        Ok(indices
            .into_par_iter()
            .enumerate()
            .map(|(row, eta)| self.family.observation(eta, 0.0, data.trial(row)).mean)
            .collect())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GlmFit {
    pub model: GlmModel,
    pub iterations: usize,
    pub converged: bool,
    pub objective: f64,
    pub max_parameter_change: f64,
    pub final_lipschitz: f64,
    pub active_parameters: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GlmAdmmReport {
    pub fit: GlmFit,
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

fn smooth_value_gradient(
    coefficients: &[f64],
    family: FamilyKind,
    data: &GlmData,
    penalty: &ElasticNetPenalty,
) -> (f64, Vec<f64>) {
    let parameters = data.design.ncols;
    let weight_sum = data.weight_sum();
    let (loss, mut gradient) = (0..data.design.nrows)
        .into_par_iter()
        .fold(
            || (0.0, vec![0.0; parameters]),
            |(mut loss, mut gradient), row| {
                let eta = data.design.row_dot(row, coefficients) + data.offset(row);
                let observation = family.observation(eta, data.y[row], data.trial(row));
                let weight = data.weight(row) / weight_sum;
                loss += weight * observation.loss;
                for position in data.design.row_range(row) {
                    gradient[data.design.column_indices[position]] +=
                        weight * observation.score * data.design.values[position];
                }
                (loss, gradient)
            },
        )
        .reduce(
            || (0.0, vec![0.0; parameters]),
            |(left_loss, mut left_gradient), (right_loss, right_gradient)| {
                for (left, right) in left_gradient.iter_mut().zip(right_gradient) {
                    *left += right;
                }
                (left_loss + right_loss, left_gradient)
            },
        );
    let mut objective = loss;
    for parameter in 0..parameters {
        objective += penalty.l2[parameter] * coefficients[parameter] * coefficients[parameter];
        gradient[parameter] += 2.0 * penalty.l2[parameter] * coefficients[parameter];
    }
    (objective, gradient)
}

pub fn glm_smooth_value(
    coefficients: &[f64],
    family: FamilyKind,
    data: &GlmData,
    penalty: &ElasticNetPenalty,
) -> Result<f64> {
    data.validate(family)?;
    penalty.validate(data.design.ncols)?;
    ensure!(
        coefficients.len() == data.design.ncols,
        "coefficient length mismatch"
    );
    Ok(smooth_value_gradient(coefficients, family, data, penalty).0)
}

pub fn glm_gradient(
    coefficients: &[f64],
    family: FamilyKind,
    data: &GlmData,
    penalty: &ElasticNetPenalty,
) -> Result<Vec<f64>> {
    data.validate(family)?;
    penalty.validate(data.design.ncols)?;
    ensure!(
        coefficients.len() == data.design.ncols,
        "coefficient length mismatch"
    );
    Ok(smooth_value_gradient(coefficients, family, data, penalty).1)
}

fn proximal(candidate: &[f64], step: f64, l1: &[f64]) -> Vec<f64> {
    candidate
        .iter()
        .zip(l1)
        .map(|(&value, &rate)| value.signum() * (value.abs() - step * rate).max(0.0))
        .collect()
}

fn l1_value(coefficients: &[f64], rates: &[f64]) -> f64 {
    coefficients
        .iter()
        .zip(rates)
        .map(|(&value, &rate)| rate * value.abs())
        .sum()
}

pub fn solve_glm_fista(
    family: FamilyKind,
    data: &GlmData,
    penalty: &ElasticNetPenalty,
    config: &GlmFistaConfig,
    initial: Option<&[f64]>,
) -> Result<GlmFit> {
    data.validate(family)?;
    penalty.validate(data.design.ncols)?;
    ensure!(config.max_iterations > 0, "max iterations must be positive");
    ensure!(config.tolerance >= 0.0, "tolerance cannot be negative");
    ensure!(
        config.initial_lipschitz.is_finite() && config.initial_lipschitz > 0.0,
        "initial Lipschitz estimate must be positive"
    );
    ensure!(
        config.backtracking_multiplier > 1.0,
        "backtracking multiplier must exceed one"
    );
    let parameters = data.design.ncols;
    let mut current = initial.map_or_else(|| vec![0.0; parameters], ToOwned::to_owned);
    ensure!(
        current.len() == parameters,
        "initial coefficient length mismatch"
    );
    ensure!(
        current.iter().all(|value| value.is_finite()),
        "initial coefficients contain a non-finite value"
    );
    let mut momentum = current.clone();
    let mut t = 1.0_f64;
    let mut lipschitz = config.initial_lipschitz;
    let mut max_change = f64::INFINITY;
    let mut converged = false;
    let mut completed = 0;

    for iteration in 0..config.max_iterations {
        let previous = current.clone();
        let (base_value, gradient) = smooth_value_gradient(&momentum, family, data, penalty);
        let mut accepted = None;
        for backtrack in 0..=config.max_backtracking_steps {
            let step = 1.0 / lipschitz;
            let gradient_step = momentum
                .iter()
                .zip(&gradient)
                .map(|(&value, &derivative)| value - step * derivative)
                .collect::<Vec<_>>();
            let candidate = proximal(&gradient_step, step, &penalty.l1);
            let difference = candidate
                .iter()
                .zip(&momentum)
                .map(|(&left, &right)| left - right)
                .collect::<Vec<_>>();
            let candidate_smooth = smooth_value_gradient(&candidate, family, data, penalty).0;
            let linear = gradient
                .iter()
                .zip(&difference)
                .map(|(&left, &right)| left * right)
                .sum::<f64>();
            let norm = difference.iter().map(|value| value * value).sum::<f64>();
            let bound = base_value + linear + 0.5 * lipschitz * norm;
            if candidate_smooth <= bound + 1e-12 * (1.0 + bound.abs()) {
                accepted = Some(candidate);
                break;
            }
            if backtrack == config.max_backtracking_steps {
                bail!("GLM FISTA line search failed after {backtrack} expansions");
            }
            lipschitz *= config.backtracking_multiplier;
        }
        current = accepted.expect("line search either accepts or returns an error");
        completed = iteration + 1;
        max_change = current
            .iter()
            .zip(&previous)
            .map(|(&left, &right)| (left - right).abs())
            .fold(0.0, f64::max);
        if max_change <= config.tolerance {
            converged = true;
            break;
        }

        let mut t_next = 0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt());
        if config.adaptive_restart {
            let direction = momentum
                .iter()
                .zip(&previous)
                .zip(current.iter().zip(&previous))
                .map(|((&accelerated, &old), (&new, &same_old))| {
                    (accelerated - old) * (new - same_old)
                })
                .sum::<f64>();
            if direction > 0.0 {
                t_next = 1.0;
            }
        }
        let factor = (t - 1.0) / t_next;
        momentum = current
            .iter()
            .zip(&previous)
            .map(|(&new, &old)| new + factor * (new - old))
            .collect();
        t = t_next;
        lipschitz = (lipschitz * config.lipschitz_decay).max(1e-12);
    }

    if penalty.l1.iter().all(|rate| *rate == 0.0) && config.newton_polish_steps > 0 {
        let mut warm_direction: Option<Vec<f64>> = None;
        for _ in 0..config.newton_polish_steps {
            let (value, gradient) = smooth_value_gradient(&current, family, data, penalty);
            let max_gradient = gradient.iter().map(|value| value.abs()).fold(0.0, f64::max);
            if max_gradient <= config.tolerance.max(1e-10) {
                converged = true;
                break;
            }
            let diagonal = glm_fisher_diagonal(&current, family, data, penalty)?
                .into_iter()
                .map(|value| (value + config.newton_damping).max(1e-12))
                .collect::<Vec<_>>();
            let right_hand_side = gradient.iter().map(|value| -value).collect::<Vec<_>>();
            let (direction, breakdown) = if parameters <= 512 {
                let mut hessian = DMatrix::<f64>::zeros(parameters, parameters);
                for column in 0..parameters {
                    let mut basis = vec![0.0; parameters];
                    basis[column] = 1.0;
                    let applied =
                        glm_hessian_vector_product(&current, family, data, penalty, &basis)?;
                    for row in 0..parameters {
                        hessian[(row, column)] = applied[row];
                    }
                }
                hessian = 0.5 * (&hessian + hessian.transpose());
                for parameter in 0..parameters {
                    hessian[(parameter, parameter)] += config.newton_damping;
                }
                let eigen = SymmetricEigen::new(hessian);
                let largest = eigen
                    .eigenvalues
                    .iter()
                    .map(|value| value.abs())
                    .fold(0.0, f64::max);
                let cutoff = 1e-12 * largest.max(1.0);
                let projected =
                    eigen.eigenvectors.transpose() * DVector::from_column_slice(&right_hand_side);
                let solved = DVector::from_iterator(
                    parameters,
                    projected
                        .iter()
                        .zip(eigen.eigenvalues.iter())
                        .map(|(&value, &eigenvalue)| {
                            if eigenvalue.abs() > cutoff {
                                value / eigenvalue
                            } else {
                                0.0
                            }
                        }),
                );
                let output = eigen.eigenvectors * solved;
                (output.iter().copied().collect::<Vec<_>>(), false)
            } else {
                let report = preconditioned_conjugate_gradient(
                    |vector| {
                        let mut output =
                            glm_hessian_vector_product(&current, family, data, penalty, vector)
                                .expect("validated GLM HVP");
                        for (value, &direction) in output.iter_mut().zip(vector) {
                            *value += config.newton_damping * direction;
                        }
                        output
                    },
                    &right_hand_side,
                    warm_direction.as_deref(),
                    &diagonal,
                    KrylovConfig {
                        rtol: 1e-8,
                        atol: 1e-10,
                        max_steps: config.newton_cg_steps,
                    },
                );
                (report.solution, report.breakdown)
            };
            if breakdown || direction.iter().any(|value| !value.is_finite()) {
                break;
            }
            let mut step = 1.0;
            let mut accepted = None;
            for _ in 0..30 {
                let candidate = current
                    .iter()
                    .zip(&direction)
                    .map(|(&coefficient, &direction)| coefficient + step * direction)
                    .collect::<Vec<_>>();
                let candidate_value = smooth_value_gradient(&candidate, family, data, penalty).0;
                if candidate_value <= value {
                    accepted = Some(candidate);
                    break;
                }
                step *= 0.5;
            }
            let Some(candidate) = accepted else {
                break;
            };
            max_change = candidate
                .iter()
                .zip(&current)
                .map(|(&left, &right)| (left - right).abs())
                .fold(0.0, f64::max);
            current = candidate;
            warm_direction = Some(direction);
        }
    }

    let smooth = smooth_value_gradient(&current, family, data, penalty).0;
    let objective = smooth + l1_value(&current, &penalty.l1);
    ensure!(objective.is_finite(), "final GLM objective is not finite");
    let active_parameters = current.iter().filter(|value| value.abs() > 1e-10).count();
    Ok(GlmFit {
        model: GlmModel {
            family,
            coefficients: current,
        },
        iterations: completed,
        converged,
        objective,
        max_parameter_change: max_change,
        final_lipschitz: lipschitz,
        active_parameters,
    })
}

fn glm_augmented_value(
    coefficients: &[f64],
    family: FamilyKind,
    data: &GlmData,
    penalty: &ElasticNetPenalty,
    consensus: &[f64],
    scaled_dual: &[f64],
    rho: f64,
) -> f64 {
    let smooth = smooth_value_gradient(coefficients, family, data, penalty).0;
    let quadratic = coefficients
        .iter()
        .zip(consensus)
        .zip(scaled_dual)
        .map(|((&x, &z), &u)| {
            let residual = x - z + u;
            residual * residual
        })
        .sum::<f64>();
    smooth + 0.5 * rho * quadratic
}

#[allow(clippy::too_many_arguments)]
fn glm_admm_smooth_subproblem(
    family: FamilyKind,
    data: &GlmData,
    penalty: &ElasticNetPenalty,
    initial: &[f64],
    consensus: &[f64],
    scaled_dual: &[f64],
    rho: f64,
    config: &AdmmConfig,
) -> Result<(Vec<f64>, usize, usize, usize)> {
    let parameters = data.design.ncols;
    let mut coefficients = initial.to_vec();
    let mut completed = 0;
    let mut cg_iterations = 0;
    let mut cg_failures = 0;
    for iteration in 0..config.x_max_iterations {
        let (_, mut gradient) = smooth_value_gradient(&coefficients, family, data, penalty);
        for parameter in 0..parameters {
            gradient[parameter] +=
                rho * (coefficients[parameter] - consensus[parameter] + scaled_dual[parameter]);
        }
        let gradient_norm = gradient
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        let coefficient_norm = coefficients
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        if gradient_norm <= config.x_gradient_tolerance * (1.0 + coefficient_norm) {
            break;
        }
        let diagonal = glm_fisher_diagonal(&coefficients, family, data, penalty)?
            .into_iter()
            .map(|value| (value + rho + config.x_damping).max(1e-12))
            .collect::<Vec<_>>();
        let rhs = gradient.iter().map(|value| -value).collect::<Vec<_>>();
        let report = preconditioned_conjugate_gradient(
            |direction| {
                let mut applied =
                    glm_hessian_vector_product(&coefficients, family, data, penalty, direction)
                        .unwrap_or_else(|_| vec![f64::NAN; parameters]);
                for (value, &input) in applied.iter_mut().zip(direction) {
                    *value += (rho + config.x_damping) * input;
                }
                applied
            },
            &rhs,
            None,
            &diagonal,
            KrylovConfig {
                rtol: config.x_cg_rtol,
                atol: config.x_cg_atol,
                max_steps: config.x_cg_max_steps,
            },
        );
        cg_iterations += report.iterations;
        let mut direction = report.solution;
        let directional_derivative = gradient
            .iter()
            .zip(&direction)
            .map(|(&left, &right)| left * right)
            .sum::<f64>();
        if !report.converged
            || report.breakdown
            || direction.iter().any(|value| !value.is_finite())
            || directional_derivative >= 0.0
        {
            cg_failures += 1;
            direction = gradient
                .iter()
                .zip(&diagonal)
                .map(|(&value, &diagonal)| -value / diagonal)
                .collect();
        }
        let base = glm_augmented_value(
            &coefficients,
            family,
            data,
            penalty,
            consensus,
            scaled_dual,
            rho,
        );
        let slope = gradient
            .iter()
            .zip(&direction)
            .map(|(&left, &right)| left * right)
            .sum::<f64>()
            .min(-1e-16);
        let mut step = 1.0;
        let mut accepted = None;
        for _ in 0..config.line_search_steps {
            let candidate = coefficients
                .iter()
                .zip(&direction)
                .map(|(&value, &direction)| value + step * direction)
                .collect::<Vec<_>>();
            let value = glm_augmented_value(
                &candidate,
                family,
                data,
                penalty,
                consensus,
                scaled_dual,
                rho,
            );
            if value <= base + 1e-4 * step * slope {
                accepted = Some(candidate);
                break;
            }
            step *= 0.5;
        }
        let Some(candidate) = accepted else {
            break;
        };
        coefficients = candidate;
        completed = iteration + 1;
    }
    Ok((coefficients, completed, cg_iterations, cg_failures))
}

pub fn solve_glm_admm(
    family: FamilyKind,
    data: &GlmData,
    penalty: &ElasticNetPenalty,
    config: &AdmmConfig,
    initial: Option<&[f64]>,
    warm_start: Option<AdmmState>,
) -> Result<GlmAdmmReport> {
    data.validate(family)?;
    penalty.validate(data.design.ncols)?;
    config.validate()?;
    let parameters = data.design.ncols;
    let initial = initial.map_or_else(|| vec![0.0; parameters], ToOwned::to_owned);
    ensure!(
        initial.len() == parameters,
        "ADMM initial coefficient shape mismatch"
    );
    let mut state =
        warm_start.unwrap_or_else(|| AdmmState::from_parameters(&initial, config.initial_rho));
    state.validate(parameters)?;
    state.rho = state.rho.clamp(config.minimum_rho, config.maximum_rho);
    let mut primal_residual_norm = f64::INFINITY;
    let mut dual_residual_norm = f64::INFINITY;
    let mut primal_tolerance = f64::INFINITY;
    let mut dual_tolerance = f64::INFINITY;
    let mut stationarity_residual_norm = f64::INFINITY;
    let mut stationarity_tolerance = f64::INFINITY;
    let mut rho_updates = 0;
    let mut smooth_iterations = 0;
    let mut cg_iterations = 0;
    let mut cg_failures = 0;
    let mut iterations = 0;
    let mut converged = false;

    for iteration in 0..config.max_iterations {
        let (smooth, inner, inner_cg, inner_failures) = glm_admm_smooth_subproblem(
            family,
            data,
            penalty,
            &state.smooth_parameters,
            &state.consensus_parameters,
            &state.scaled_dual,
            state.rho,
            config,
        )?;
        state.smooth_parameters = smooth;
        smooth_iterations += inner;
        cg_iterations += inner_cg;
        cg_failures += inner_failures;
        let previous_consensus = state.consensus_parameters.clone();
        let relaxed = state
            .smooth_parameters
            .iter()
            .zip(&previous_consensus)
            .map(|(&x, &old_z)| config.over_relaxation * x + (1.0 - config.over_relaxation) * old_z)
            .collect::<Vec<_>>();
        for (parameter, &relaxed_value) in relaxed.iter().enumerate() {
            let input = relaxed_value + state.scaled_dual[parameter];
            let threshold = penalty.l1[parameter] / state.rho;
            state.consensus_parameters[parameter] =
                input.signum() * (input.abs() - threshold).max(0.0);
            state.scaled_dual[parameter] += relaxed_value - state.consensus_parameters[parameter];
        }
        primal_residual_norm = state
            .smooth_parameters
            .iter()
            .zip(&state.consensus_parameters)
            .map(|(&x, &z)| (x - z) * (x - z))
            .sum::<f64>()
            .sqrt();
        dual_residual_norm = state
            .consensus_parameters
            .iter()
            .zip(&previous_consensus)
            .map(|(&z, &old_z)| {
                let value = state.rho * (z - old_z);
                value * value
            })
            .sum::<f64>()
            .sqrt();
        let smooth_norm = state
            .smooth_parameters
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        let consensus_norm = state
            .consensus_parameters
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        let dual_norm = state
            .scaled_dual
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        primal_tolerance = (parameters as f64).sqrt() * config.absolute_tolerance
            + config.relative_tolerance * smooth_norm.max(consensus_norm);
        dual_tolerance = (parameters as f64).sqrt() * config.absolute_tolerance
            + config.relative_tolerance * state.rho * dual_norm;
        let (_, smooth_gradient) =
            smooth_value_gradient(&state.consensus_parameters, family, data, penalty);
        stationarity_residual_norm = smooth_gradient
            .iter()
            .zip(&state.consensus_parameters)
            .zip(&penalty.l1)
            .map(|((&gradient, &coefficient), &rate)| {
                let violation = if coefficient.abs() > 1e-10 {
                    gradient + rate * coefficient.signum()
                } else {
                    gradient.signum() * (gradient.abs() - rate).max(0.0)
                };
                violation * violation
            })
            .sum::<f64>()
            .sqrt();
        stationarity_tolerance = (parameters as f64).sqrt() * config.stationarity_tolerance;
        iterations = iteration + 1;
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
                for value in &mut state.scaled_dual {
                    *value *= old_rho / state.rho;
                }
                rho_updates += 1;
            }
        }
    }
    let coefficients = state.consensus_parameters.clone();
    let smooth = smooth_value_gradient(&coefficients, family, data, penalty).0;
    let objective = smooth + l1_value(&coefficients, &penalty.l1);
    ensure!(objective.is_finite(), "ADMM GLM objective is not finite");
    let active_parameters = coefficients
        .iter()
        .filter(|value| value.abs() > 1e-10)
        .count();
    Ok(GlmAdmmReport {
        fit: GlmFit {
            model: GlmModel {
                family,
                coefficients,
            },
            iterations,
            converged,
            objective,
            max_parameter_change: primal_residual_norm,
            final_lipschitz: state.rho,
            active_parameters,
        },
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

#[allow(clippy::too_many_arguments)]
pub fn solve_glm(
    method: SolverMethod,
    family: FamilyKind,
    data: &GlmData,
    penalty: &ElasticNetPenalty,
    fista: &GlmFistaConfig,
    admm: &AdmmConfig,
    initial: Option<&[f64]>,
) -> Result<GlmFit> {
    match method {
        SolverMethod::Fista => solve_glm_fista(family, data, penalty, fista, initial),
        SolverMethod::Admm => Ok(solve_glm_admm(family, data, penalty, admm, initial, None)?.fit),
    }
}

pub fn glm_hessian_vector_product(
    coefficients: &[f64],
    family: FamilyKind,
    data: &GlmData,
    penalty: &ElasticNetPenalty,
    vector: &[f64],
) -> Result<Vec<f64>> {
    data.validate(family)?;
    penalty.validate(data.design.ncols)?;
    let parameters = data.design.ncols;
    ensure!(
        coefficients.len() == parameters && vector.len() == parameters,
        "HVP vector length mismatch"
    );
    let weight_sum = data.weight_sum();
    let mut output = (0..data.design.nrows)
        .into_par_iter()
        .fold(
            || vec![0.0; parameters],
            |mut local, row| {
                let eta = data.design.row_dot(row, coefficients) + data.offset(row);
                let curvature = family
                    .observation(eta, data.y[row], data.trial(row))
                    .curvature;
                let direction = data.design.row_dot(row, vector);
                let factor = data.weight(row) * curvature * direction / weight_sum;
                for position in data.design.row_range(row) {
                    local[data.design.column_indices[position]] +=
                        factor * data.design.values[position];
                }
                local
            },
        )
        .reduce(
            || vec![0.0; parameters],
            |mut left, right| {
                for (left, right) in left.iter_mut().zip(right) {
                    *left += right;
                }
                left
            },
        );
    for parameter in 0..parameters {
        output[parameter] += 2.0 * penalty.l2[parameter] * vector[parameter];
    }
    Ok(output)
}

pub fn glm_fisher_diagonal(
    coefficients: &[f64],
    family: FamilyKind,
    data: &GlmData,
    penalty: &ElasticNetPenalty,
) -> Result<Vec<f64>> {
    data.validate(family)?;
    penalty.validate(data.design.ncols)?;
    ensure!(
        coefficients.len() == data.design.ncols,
        "coefficient length mismatch"
    );
    let parameters = data.design.ncols;
    let weight_sum = data.weight_sum();
    let mut diagonal = (0..data.design.nrows)
        .into_par_iter()
        .fold(
            || vec![0.0; parameters],
            |mut local, row| {
                let eta = data.design.row_dot(row, coefficients) + data.offset(row);
                let curvature = family
                    .observation(eta, data.y[row], data.trial(row))
                    .curvature;
                let factor = data.weight(row) * curvature / weight_sum;
                for position in data.design.row_range(row) {
                    let value = data.design.values[position];
                    local[data.design.column_indices[position]] += factor * value * value;
                }
                local
            },
        )
        .reduce(
            || vec![0.0; parameters],
            |mut left, right| {
                for (left, right) in left.iter_mut().zip(right) {
                    *left += right;
                }
                left
            },
        );
    for (parameter, value) in diagonal.iter_mut().enumerate() {
        *value += 2.0 * penalty.l2[parameter];
    }
    Ok(diagonal)
}

pub fn nonzero_columns(design: &SparseDesign) -> BTreeSet<usize> {
    design.column_indices.iter().copied().collect()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MultinomialData {
    pub design: SparseDesign,
    /// Row-major class counts or multiple-fractional responses. Row sums are trial totals.
    pub outcomes: Vec<f64>,
    pub classes: usize,
    #[serde(default)]
    pub weights: Option<Vec<f64>>,
    #[serde(default)]
    pub frequency_weights: Option<Vec<f64>>,
    #[serde(default)]
    pub cluster_ids: Option<Vec<u64>>,
}

impl MultinomialData {
    pub fn validate(&self) -> Result<()> {
        self.design.validate()?;
        ensure!(
            self.classes >= 2,
            "multinomial model needs at least two classes"
        );
        ensure!(
            self.outcomes.len() == self.design.nrows * self.classes,
            "multinomial outcome shape mismatch"
        );
        for row in 0..self.design.nrows {
            let outcomes = &self.outcomes[row * self.classes..(row + 1) * self.classes];
            ensure!(
                outcomes
                    .iter()
                    .all(|value| value.is_finite() && *value >= 0.0)
                    && outcomes.iter().sum::<f64>() > 0.0,
                "multinomial outcomes must be finite, nonnegative, and have a positive row sum"
            );
        }
        for weights in [&self.weights, &self.frequency_weights]
            .into_iter()
            .flatten()
        {
            ensure!(weights.len() == self.design.nrows, "weight length mismatch");
            ensure!(
                weights
                    .iter()
                    .all(|value| value.is_finite() && *value >= 0.0),
                "weights must be finite and nonnegative"
            );
        }
        if let Some(ids) = &self.cluster_ids {
            ensure!(ids.len() == self.design.nrows, "cluster ID length mismatch");
        }
        ensure!(self.weight_sum() > 0.0, "all multinomial weights are zero");
        Ok(())
    }

    fn weight(&self, row: usize) -> f64 {
        self.weights.as_ref().map_or(1.0, |values| values[row])
            * self
                .frequency_weights
                .as_ref()
                .map_or(1.0, |values| values[row])
    }

    fn weight_sum(&self) -> f64 {
        (0..self.design.nrows).map(|row| self.weight(row)).sum()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MultinomialModel {
    pub classes: usize,
    /// Class-major coefficients for classes 1..K-1; class zero is the reference.
    pub coefficients: Vec<f64>,
}

impl MultinomialModel {
    pub fn predict_probabilities(&self, design: &SparseDesign) -> Result<Vec<f64>> {
        ensure!(self.classes >= 2, "invalid multinomial class count");
        ensure!(
            self.coefficients.len() == (self.classes - 1) * design.ncols,
            "multinomial coefficient length mismatch"
        );
        Ok((0..design.nrows)
            .into_par_iter()
            .flat_map_iter(|row| {
                let mut logits = Vec::with_capacity(self.classes);
                logits.push(0.0);
                for class in 1..self.classes {
                    logits.push(design.row_dot(
                        row,
                        &self.coefficients[(class - 1) * design.ncols..class * design.ncols],
                    ));
                }
                let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let denominator = logits
                    .iter()
                    .map(|value| (value - maximum).exp())
                    .sum::<f64>();
                logits
                    .into_iter()
                    .map(move |value| (value - maximum).exp() / denominator)
            })
            .collect())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MultinomialFit {
    pub model: MultinomialModel,
    pub iterations: usize,
    pub converged: bool,
    pub objective: f64,
    pub max_parameter_change: f64,
    pub final_lipschitz: f64,
}

fn multinomial_smooth_value_gradient(
    coefficients: &[f64],
    data: &MultinomialData,
    penalty: &ElasticNetPenalty,
) -> (f64, Vec<f64>) {
    let p = data.design.ncols;
    let parameters = p * (data.classes - 1);
    let weight_sum = data.weight_sum();
    let (mut loss, mut gradient) = (0..data.design.nrows)
        .into_par_iter()
        .fold(
            || (0.0, vec![0.0; parameters]),
            |(mut loss, mut gradient), row| {
                let outcomes = &data.outcomes[row * data.classes..(row + 1) * data.classes];
                let trials = outcomes.iter().sum::<f64>();
                let mut logits = vec![0.0; data.classes];
                for class in 1..data.classes {
                    logits[class] = data
                        .design
                        .row_dot(row, &coefficients[(class - 1) * p..class * p]);
                }
                let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum_exp = logits
                    .iter()
                    .map(|value| (value - maximum).exp())
                    .sum::<f64>();
                let log_denominator = maximum + sum_exp.ln();
                let weight = data.weight(row) / weight_sum;
                loss += weight
                    * (trials * log_denominator
                        - outcomes
                            .iter()
                            .zip(&logits)
                            .map(|(outcome, logit)| outcome * logit)
                            .sum::<f64>());
                for class in 1..data.classes {
                    let probability = (logits[class] - maximum).exp() / sum_exp;
                    let score = weight * (trials * probability - outcomes[class]);
                    for position in data.design.row_range(row) {
                        let parameter = (class - 1) * p + data.design.column_indices[position];
                        gradient[parameter] += score * data.design.values[position];
                    }
                }
                (loss, gradient)
            },
        )
        .reduce(
            || (0.0, vec![0.0; parameters]),
            |(left_loss, mut left_gradient), (right_loss, right_gradient)| {
                for (left, right) in left_gradient.iter_mut().zip(right_gradient) {
                    *left += right;
                }
                (left_loss + right_loss, left_gradient)
            },
        );
    for parameter in 0..parameters {
        loss += penalty.l2[parameter] * coefficients[parameter].powi(2);
        gradient[parameter] += 2.0 * penalty.l2[parameter] * coefficients[parameter];
    }
    (loss, gradient)
}

pub fn solve_multinomial_fista(
    data: &MultinomialData,
    penalty: &ElasticNetPenalty,
    config: &GlmFistaConfig,
    initial: Option<&[f64]>,
) -> Result<MultinomialFit> {
    data.validate()?;
    let parameters = data.design.ncols * (data.classes - 1);
    penalty.validate(parameters)?;
    let mut current = initial.map_or_else(|| vec![0.0; parameters], ToOwned::to_owned);
    ensure!(
        current.len() == parameters,
        "initial coefficient length mismatch"
    );
    let mut momentum = current.clone();
    let mut t = 1.0_f64;
    let mut lipschitz = config.initial_lipschitz;
    let mut max_change = f64::INFINITY;
    let mut converged = false;
    let mut completed = 0;
    for iteration in 0..config.max_iterations {
        let previous = current.clone();
        let (base, gradient) = multinomial_smooth_value_gradient(&momentum, data, penalty);
        let mut accepted = None;
        for backtrack in 0..=config.max_backtracking_steps {
            let step = 1.0 / lipschitz;
            let gradient_step = momentum
                .iter()
                .zip(&gradient)
                .map(|(&value, &derivative)| value - step * derivative)
                .collect::<Vec<_>>();
            let candidate = proximal(&gradient_step, step, &penalty.l1);
            let difference = candidate
                .iter()
                .zip(&momentum)
                .map(|(&left, &right)| left - right)
                .collect::<Vec<_>>();
            let smooth = multinomial_smooth_value_gradient(&candidate, data, penalty).0;
            let bound = base
                + gradient
                    .iter()
                    .zip(&difference)
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                + 0.5 * lipschitz * difference.iter().map(|value| value * value).sum::<f64>();
            if smooth <= bound + 1e-12 * (1.0 + bound.abs()) {
                accepted = Some(candidate);
                break;
            }
            if backtrack == config.max_backtracking_steps {
                bail!("multinomial FISTA line search failed");
            }
            lipschitz *= config.backtracking_multiplier;
        }
        current = accepted.expect("line search accepts or returns an error");
        completed = iteration + 1;
        max_change = current
            .iter()
            .zip(&previous)
            .map(|(&left, &right)| (left - right).abs())
            .fold(0.0, f64::max);
        if max_change <= config.tolerance {
            converged = true;
            break;
        }
        let t_next = 0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt());
        let factor = (t - 1.0) / t_next;
        momentum = current
            .iter()
            .zip(&previous)
            .map(|(&new, &old)| new + factor * (new - old))
            .collect();
        t = t_next;
        lipschitz = (lipschitz * config.lipschitz_decay).max(1e-12);
    }
    let objective = multinomial_smooth_value_gradient(&current, data, penalty).0
        + l1_value(&current, &penalty.l1);
    Ok(MultinomialFit {
        model: MultinomialModel {
            classes: data.classes,
            coefficients: current,
        },
        iterations: completed,
        converged,
        objective,
        max_parameter_change: max_change,
        final_lipschitz: lipschitz,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense_data(y: Vec<f64>, x: Vec<f64>, nrows: usize, ncols: usize) -> GlmData {
        GlmData {
            design: SparseDesign::from_dense(x, nrows, ncols, Vec::new(), 0.0).unwrap(),
            y,
            weights: None,
            frequency_weights: None,
            offsets: None,
            trials: None,
            cluster_ids: None,
        }
    }

    #[test]
    fn weighted_fractional_logit_converges_and_hvp_matches_gradient_difference() {
        let mut data = dense_data(
            vec![0.0, 0.2, 0.8, 1.0],
            vec![1.0, -2.0, 1.0, -0.5, 1.0, 0.5, 1.0, 2.0],
            4,
            2,
        );
        data.weights = Some(vec![1.0, 2.0, 3.0, 1.0]);
        let penalty = ElasticNetPenalty::zeros(2);
        let fit = solve_glm_fista(
            FamilyKind::Bernoulli,
            &data,
            &penalty,
            &GlmFistaConfig::default(),
            None,
        )
        .unwrap();
        assert!(fit.converged);
        let direction = [0.3, -0.7];
        let analytic = glm_hessian_vector_product(
            &fit.model.coefficients,
            FamilyKind::Bernoulli,
            &data,
            &penalty,
            &direction,
        )
        .unwrap();
        let h = 1e-5;
        let plus = fit
            .model
            .coefficients
            .iter()
            .zip(direction)
            .map(|(&value, direction)| value + h * direction)
            .collect::<Vec<_>>();
        let minus = fit
            .model
            .coefficients
            .iter()
            .zip(direction)
            .map(|(&value, direction)| value - h * direction)
            .collect::<Vec<_>>();
        let gradient_plus = glm_gradient(&plus, FamilyKind::Bernoulli, &data, &penalty).unwrap();
        let gradient_minus = glm_gradient(&minus, FamilyKind::Bernoulli, &data, &penalty).unwrap();
        for parameter in 0..2 {
            let numeric = (gradient_plus[parameter] - gradient_minus[parameter]) / (2.0 * h);
            assert!((analytic[parameter] - numeric).abs() < 1e-7);
        }
    }

    #[test]
    fn frequency_weights_equal_row_replication() {
        let mut weighted = dense_data(vec![0.0, 1.0], vec![1.0, -1.0, 1.0, 2.0], 2, 2);
        weighted.frequency_weights = Some(vec![3.0, 2.0]);
        let repeated = dense_data(
            vec![0.0, 0.0, 0.0, 1.0, 1.0],
            vec![1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 2.0, 1.0, 2.0],
            5,
            2,
        );
        let penalty = ElasticNetPenalty::broadcast(2, 0.0, 1e-4, false);
        let config = GlmFistaConfig::default();
        let a = solve_glm_fista(FamilyKind::Bernoulli, &weighted, &penalty, &config, None).unwrap();
        let b = solve_glm_fista(FamilyKind::Bernoulli, &repeated, &penalty, &config, None).unwrap();
        for (left, right) in a.model.coefficients.iter().zip(&b.model.coefficients) {
            assert!((left - right).abs() < 1e-7);
        }
    }

    #[test]
    fn weighted_logit_admm_matches_fista() {
        let design = SparseDesign::from_dense(
            vec![1.0, -2.0, 1.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 2.0],
            5,
            2,
            vec!["intercept".into(), "x".into()],
            0.0,
        )
        .unwrap();
        let data = GlmData {
            design,
            y: vec![0.05, 0.15, 0.45, 0.8, 0.95],
            weights: Some(vec![1.0, 2.0, 1.5, 0.8, 1.2]),
            frequency_weights: None,
            offsets: None,
            trials: None,
            cluster_ids: None,
        };
        let penalty = ElasticNetPenalty {
            l1: vec![0.0, 0.03],
            l2: vec![0.0, 0.01],
        };
        let fista = solve_glm_fista(
            FamilyKind::Bernoulli,
            &data,
            &penalty,
            &GlmFistaConfig::default(),
            None,
        )
        .unwrap();
        let admm = solve_glm_admm(
            FamilyKind::Bernoulli,
            &data,
            &penalty,
            &AdmmConfig {
                max_iterations: 500,
                absolute_tolerance: 1e-6,
                relative_tolerance: 1e-5,
                log_every: 0,
                ..Default::default()
            },
            None,
            None,
        )
        .unwrap();
        assert!(admm.fit.converged);
        assert!((admm.fit.objective - fista.objective).abs() < 2e-5);
        assert!(admm.primal_residual_norm <= admm.primal_tolerance);
        assert!(admm.dual_residual_norm <= admm.dual_tolerance);
    }

    #[test]
    fn multinomial_and_multiple_fractional_responses_fit_softmax() {
        let design = SparseDesign::from_dense(
            vec![1.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 2.0],
            4,
            2,
            vec!["intercept".to_owned(), "x".to_owned()],
            0.0,
        )
        .unwrap();
        let data = MultinomialData {
            design,
            outcomes: vec![0.8, 0.1, 0.1, 0.4, 0.4, 0.2, 0.1, 0.5, 0.4, 0.05, 0.2, 0.75],
            classes: 3,
            weights: Some(vec![1.0, 2.0, 1.0, 1.0]),
            frequency_weights: None,
            cluster_ids: None,
        };
        let fit = solve_multinomial_fista(
            &data,
            &ElasticNetPenalty::broadcast(4, 0.0, 1e-5, false),
            &GlmFistaConfig::default(),
            None,
        )
        .unwrap();
        let probabilities = fit.model.predict_probabilities(&data.design).unwrap();
        for row in 0..data.design.nrows {
            let sum = probabilities[row * 3..(row + 1) * 3].iter().sum::<f64>();
            assert!((sum - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn gaussian_binomial_and_poisson_offset_paths_are_finite() {
        let design = SparseDesign::from_dense(
            vec![1.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 2.0],
            4,
            2,
            Vec::new(),
            0.0,
        )
        .unwrap();
        for (family, y, trials, offsets) in [
            (FamilyKind::Gaussian, vec![-1.0, 0.1, 1.1, 2.0], None, None),
            (
                FamilyKind::Binomial,
                vec![1.0, 4.0, 7.0, 9.0],
                Some(vec![10.0; 4]),
                None,
            ),
            (
                FamilyKind::Poisson,
                vec![1.0, 2.0, 5.0, 9.0],
                None,
                Some(vec![0.0, 0.2, -0.1, 0.3]),
            ),
        ] {
            let data = GlmData {
                design: design.clone(),
                y,
                weights: None,
                frequency_weights: None,
                offsets,
                trials,
                cluster_ids: None,
            };
            let fit = solve_glm_fista(
                family,
                &data,
                &ElasticNetPenalty::broadcast(2, 0.0, 1e-5, false),
                &GlmFistaConfig::default(),
                None,
            )
            .unwrap();
            assert!(fit.objective.is_finite());
            assert!(
                fit.model
                    .predict(&data)
                    .unwrap()
                    .iter()
                    .all(|value| value.is_finite())
            );
        }
    }
}
