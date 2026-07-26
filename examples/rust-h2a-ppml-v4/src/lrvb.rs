//! Matrix-free linear-response variational Bayes (LRVB).
//!
//! In general the LRVB covariance of a target `g(u)` is
//! `J H_eta^{-1} J^T`, where `J = d E_q[g(u)] / d eta`.  For `g(u) = u`
//! and `eta = (mu, log_std)`, `J = [I, 0]`; only in this special case is the
//! answer the top-left block of the inverse negative-ELBO Hessian.

use std::cell::RefCell;

use anyhow::{Result, bail, ensure};
use nalgebra::{DMatrix, SymmetricEigen};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::advi::{DifferentiableLogDensity, evaluate_negative_elbo, normal_probes};
use crate::math::{
    KrylovConfig, KrylovMethod, KrylovReport, minres, preconditioned_conjugate_gradient,
};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LrvbSolverChoice {
    Auto,
    Pcg,
    Minres,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct LrvbConfig {
    pub probe_samples: usize,
    pub probe_seed: u64,
    pub finite_difference_relative_step: f64,
    /// Tikhonov damping added to the stochastic negative-ELBO Hessian.
    pub damping: f64,
    pub solver: LrvbSolverChoice,
    pub krylov_rtol: f64,
    pub krylov_atol: f64,
    pub krylov_max_steps: usize,
    pub diagnostic_probes: usize,
    pub symmetry_tolerance: f64,
    pub curvature_tolerance: f64,
    pub exact_diagonal_limit: usize,
    pub diagonal_probes: usize,
    /// Dense `K x K` recovery is refused above this dimension.
    pub dense_dimension_limit: usize,
    pub covariance_eigenvalue_floor: f64,
}

impl Default for LrvbConfig {
    fn default() -> Self {
        Self {
            probe_samples: 32,
            probe_seed: 0x1A2B_5EED,
            finite_difference_relative_step: 1e-4,
            damping: 1e-8,
            solver: LrvbSolverChoice::Auto,
            krylov_rtol: 1e-7,
            krylov_atol: 1e-9,
            krylov_max_steps: 500,
            diagnostic_probes: 4,
            symmetry_tolerance: 5e-3,
            curvature_tolerance: 1e-10,
            exact_diagonal_limit: 256,
            diagonal_probes: 16,
            dense_dimension_limit: 2_000,
            covariance_eigenvalue_floor: 1e-10,
        }
    }
}

impl LrvbConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.probe_samples > 0, "LRVB needs ELBO probes");
        ensure!(
            self.finite_difference_relative_step.is_finite()
                && self.finite_difference_relative_step > 0.0,
            "LRVB finite-difference step must be positive"
        );
        ensure!(
            self.damping.is_finite() && self.damping >= 0.0,
            "LRVB damping cannot be negative"
        );
        ensure!(
            self.krylov_rtol >= 0.0 && self.krylov_atol >= 0.0 && self.krylov_max_steps > 0,
            "invalid LRVB Krylov configuration"
        );
        ensure!(
            self.diagonal_probes > 0,
            "LRVB diagonal estimator needs probes"
        );
        ensure!(
            self.dense_dimension_limit > 0,
            "LRVB dense dimension limit must be positive"
        );
        Ok(())
    }

    fn krylov(&self) -> KrylovConfig {
        KrylovConfig {
            rtol: self.krylov_rtol,
            atol: self.krylov_atol,
            max_steps: self.krylov_max_steps,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LrvbDiagnostics {
    pub eta_dimension: usize,
    pub target_dimension: usize,
    pub probe_samples: usize,
    pub maximum_relative_asymmetry: f64,
    pub minimum_probe_curvature: f64,
    pub selected_solver: KrylovMethod,
    pub damping: f64,
    pub diagonal_minimum: f64,
    pub diagonal_maximum: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LrvbSolveSummary {
    pub target_column: usize,
    pub iterations: usize,
    pub residual_norm: f64,
    pub converged: bool,
    pub breakdown: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LrvbWarmStart {
    /// One optional `2K` solve vector per requested right-hand side.
    pub solutions: Vec<Option<Vec<f64>>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LrvbColumnBlock {
    pub hyper_dimension: usize,
    pub columns: Vec<usize>,
    /// Row-major `[hyper_dimension, columns.len()]` top-half solutions.
    pub values: Vec<f64>,
    pub diagnostics: LrvbDiagnostics,
    pub solves: Vec<LrvbSolveSummary>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LrvbCovariance {
    pub dimension: usize,
    /// Row-major symmetric covariance.
    pub values: Vec<f64>,
    pub diagnostics: LrvbDiagnostics,
    pub solves: Vec<LrvbSolveSummary>,
    pub minimum_eigenvalue_before_repair: f64,
    pub eigenvalues_repaired: usize,
}

pub struct LrvbCovarianceEngine {
    pub config: LrvbConfig,
}

impl LrvbCovarianceEngine {
    pub fn new(config: LrvbConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Apply the damped Hessian of a fixed-probe negative ELBO using a centered,
    /// scale-aware finite difference and common random numbers.
    pub fn apply_elbo_hvp(
        &self,
        target: &impl DifferentiableLogDensity,
        opt_eta: &[f64],
        direction: &[f64],
    ) -> Result<Vec<f64>> {
        let probes = normal_probes(
            target.dimension(),
            self.config.probe_samples,
            self.config.probe_seed,
            true,
        )?;
        self.apply_elbo_hvp_with_probes(target, opt_eta, direction, &probes)
    }

    fn apply_elbo_hvp_with_probes(
        &self,
        target: &impl DifferentiableLogDensity,
        opt_eta: &[f64],
        direction: &[f64],
        probes: &[Vec<f64>],
    ) -> Result<Vec<f64>> {
        let dimension = 2 * target.dimension();
        ensure!(
            opt_eta.len() == dimension && direction.len() == dimension,
            "LRVB HVP shape mismatch"
        );
        ensure!(
            opt_eta
                .iter()
                .chain(direction)
                .all(|value| value.is_finite()),
            "LRVB HVP input is not finite"
        );
        let eta_norm = opt_eta
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        let direction_norm = direction
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        if direction_norm == 0.0 {
            return Ok(vec![0.0; dimension]);
        }
        let step = self.config.finite_difference_relative_step * (1.0 + eta_norm)
            / direction_norm.max(1e-12);
        let plus = opt_eta
            .iter()
            .zip(direction)
            .map(|(&eta, &value)| eta + step * value)
            .collect::<Vec<_>>();
        let minus = opt_eta
            .iter()
            .zip(direction)
            .map(|(&eta, &value)| eta - step * value)
            .collect::<Vec<_>>();
        let gradient_plus = evaluate_negative_elbo(target, &plus, probes)?.gradient;
        let gradient_minus = evaluate_negative_elbo(target, &minus, probes)?.gradient;
        let mut product = gradient_plus
            .iter()
            .zip(gradient_minus)
            .map(|(&plus, minus)| (plus - minus) / (2.0 * step))
            .collect::<Vec<_>>();
        for (value, &input) in product.iter_mut().zip(direction) {
            *value += self.config.damping * input;
        }
        ensure!(
            product.iter().all(|value| value.is_finite()),
            "LRVB HVP is not finite"
        );
        Ok(product)
    }

    fn diagnostics_and_diagonal(
        &self,
        target: &impl DifferentiableLogDensity,
        opt_eta: &[f64],
        probes: &[Vec<f64>],
    ) -> Result<(LrvbDiagnostics, Vec<f64>)> {
        let dimension = opt_eta.len();
        let mut rng = ChaCha8Rng::seed_from_u64(self.config.probe_seed ^ 0xD1A6_0057);
        let diagnostic_count = self.config.diagnostic_probes.max(1);
        let mut directions = Vec::with_capacity(diagnostic_count + 1);
        for _ in 0..=diagnostic_count {
            let mut direction = (0..dimension)
                .map(|_| if rng.random_bool(0.5) { 1.0 } else { -1.0 })
                .collect::<Vec<_>>();
            let norm = (dimension as f64).sqrt();
            for value in &mut direction {
                *value /= norm;
            }
            directions.push(direction);
        }
        let products = directions
            .iter()
            .map(|direction| self.apply_elbo_hvp_with_probes(target, opt_eta, direction, probes))
            .collect::<Result<Vec<_>>>()?;
        let minimum_probe_curvature = directions
            .iter()
            .zip(&products)
            .map(|(direction, product)| dot(direction, product))
            .fold(f64::INFINITY, f64::min);
        let mut maximum_relative_asymmetry = 0.0_f64;
        for pair in 0..diagnostic_count {
            let left = dot(&directions[pair], &products[pair + 1]);
            let right = dot(&directions[pair + 1], &products[pair]);
            maximum_relative_asymmetry = maximum_relative_asymmetry
                .max((left - right).abs() / (1.0 + left.abs().max(right.abs())));
        }
        let selected_solver = match self.config.solver {
            LrvbSolverChoice::Pcg => KrylovMethod::Pcg,
            LrvbSolverChoice::Minres => KrylovMethod::Minres,
            LrvbSolverChoice::Auto => {
                if minimum_probe_curvature > self.config.curvature_tolerance
                    && maximum_relative_asymmetry <= self.config.symmetry_tolerance
                {
                    KrylovMethod::Pcg
                } else {
                    KrylovMethod::Minres
                }
            }
        };

        let diagonal = if dimension <= self.config.exact_diagonal_limit {
            (0..dimension)
                .map(|column| {
                    let mut basis = vec![0.0; dimension];
                    basis[column] = 1.0;
                    self.apply_elbo_hvp_with_probes(target, opt_eta, &basis, probes)
                        .map(|product| product[column])
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            let mut diagonal = vec![0.0; dimension];
            let mut rng = ChaCha8Rng::seed_from_u64(self.config.probe_seed ^ 0xD1A6_0A11);
            for _ in 0..self.config.diagonal_probes {
                let direction = (0..dimension)
                    .map(|_| if rng.random_bool(0.5) { 1.0 } else { -1.0 })
                    .collect::<Vec<_>>();
                let product =
                    self.apply_elbo_hvp_with_probes(target, opt_eta, &direction, probes)?;
                for index in 0..dimension {
                    diagonal[index] +=
                        direction[index] * product[index] / self.config.diagonal_probes as f64;
                }
            }
            diagonal
        };
        let diagonal = diagonal
            .into_iter()
            .map(|value| {
                if value.is_finite() {
                    value.abs().max(self.config.damping.max(1e-10))
                } else {
                    1.0
                }
            })
            .collect::<Vec<_>>();
        let diagonal_minimum = diagonal.iter().copied().fold(f64::INFINITY, f64::min);
        let diagonal_maximum = diagonal.iter().copied().fold(0.0, f64::max);
        Ok((
            LrvbDiagnostics {
                eta_dimension: dimension,
                target_dimension: target.dimension(),
                probe_samples: probes.len(),
                maximum_relative_asymmetry,
                minimum_probe_curvature,
                selected_solver,
                damping: self.config.damping,
                diagonal_minimum,
                diagonal_maximum,
            },
            diagonal,
        ))
    }

    fn solve(
        &self,
        operator: impl Fn(&[f64]) -> Result<Vec<f64>>,
        right_hand_side: &[f64],
        initial: Option<&[f64]>,
        diagonal: &[f64],
        method: KrylovMethod,
    ) -> Result<KrylovReport> {
        let error = RefCell::new(None::<String>);
        let fallible = |direction: &[f64]| match operator(direction) {
            Ok(value) => value,
            Err(failure) => {
                *error.borrow_mut() = Some(failure.to_string());
                vec![f64::NAN; direction.len()]
            }
        };
        let report = match method {
            KrylovMethod::Pcg => preconditioned_conjugate_gradient(
                fallible,
                right_hand_side,
                initial,
                diagonal,
                self.config.krylov(),
            ),
            KrylovMethod::Minres => minres(
                fallible,
                right_hand_side,
                initial,
                diagonal,
                self.config.krylov(),
            ),
        };
        if let Some(message) = error.into_inner() {
            bail!("LRVB Hessian operator failed: {message}");
        }
        ensure!(
            report.solution.iter().all(|value| value.is_finite()),
            "LRVB Krylov solution is not finite"
        );
        Ok(report)
    }

    /// Solve selected columns of `[H_eta^{-1}]_(mu,mu)` in `O(K * columns)` output memory.
    pub fn solve_u_columns(
        &self,
        target: &impl DifferentiableLogDensity,
        opt_eta: &[f64],
        columns: &[usize],
        warm_start: Option<&mut LrvbWarmStart>,
    ) -> Result<LrvbColumnBlock> {
        self.config.validate()?;
        let hyper_dimension = target.dimension();
        ensure!(
            opt_eta.len() == 2 * hyper_dimension,
            "LRVB optimum shape mismatch"
        );
        ensure!(!columns.is_empty(), "no LRVB columns requested");
        ensure!(
            columns.iter().all(|&column| column < hyper_dimension),
            "LRVB column is out of bounds"
        );
        let probes = normal_probes(
            hyper_dimension,
            self.config.probe_samples,
            self.config.probe_seed,
            true,
        )?;
        let (diagnostics, diagonal) = self.diagnostics_and_diagonal(target, opt_eta, &probes)?;
        ensure!(
            diagnostics.maximum_relative_asymmetry <= self.config.symmetry_tolerance,
            "LRVB finite-difference operator is too asymmetric for PCG/MINRES: relative asymmetry {:.3e} exceeds {:.3e}; increase common-random-number probes or the finite-difference step",
            diagnostics.maximum_relative_asymmetry,
            self.config.symmetry_tolerance
        );
        let eta_dimension = 2 * hyper_dimension;
        let mut values = vec![0.0; hyper_dimension * columns.len()];
        let mut summaries = Vec::with_capacity(columns.len());
        let mut warm_start = warm_start;
        if let Some(warm) = warm_start.as_deref_mut()
            && warm.solutions.len() < columns.len()
        {
            warm.solutions.resize(columns.len(), None);
        }
        for (output_column, &target_column) in columns.iter().enumerate() {
            let mut right_hand_side = vec![0.0; eta_dimension];
            // This is J^T e_j for J=[I,0].
            right_hand_side[target_column] = 1.0;
            let initial = warm_start
                .as_deref()
                .and_then(|warm| warm.solutions[output_column].as_deref())
                .filter(|solution| solution.len() == eta_dimension);
            let report = self.solve(
                |direction| self.apply_elbo_hvp_with_probes(target, opt_eta, direction, &probes),
                &right_hand_side,
                initial,
                &diagonal,
                diagnostics.selected_solver,
            )?;
            ensure!(
                report.converged,
                "LRVB solve for hyperparameter {target_column} did not converge: residual={:.3e}, breakdown={}",
                report.residual_norm,
                report.breakdown
            );
            for row in 0..hyper_dimension {
                values[row * columns.len() + output_column] = report.solution[row];
            }
            if let Some(warm) = warm_start.as_deref_mut() {
                warm.solutions[output_column] = Some(report.solution.clone());
            }
            summaries.push(LrvbSolveSummary {
                target_column,
                iterations: report.iterations,
                residual_norm: report.residual_norm,
                converged: report.converged,
                breakdown: report.breakdown,
            });
        }
        Ok(LrvbColumnBlock {
            hyper_dimension,
            columns: columns.to_vec(),
            values,
            diagnostics,
            solves: summaries,
        })
    }

    /// Recover the complete corrected covariance, refusing dimensions that would
    /// accidentally allocate an impractical dense matrix.
    pub fn retrieve_corrected_covariance(
        &self,
        target: &impl DifferentiableLogDensity,
        opt_eta: &[f64],
        warm_start: Option<&mut LrvbWarmStart>,
    ) -> Result<LrvbCovariance> {
        let dimension = target.dimension();
        ensure!(
            dimension <= self.config.dense_dimension_limit,
            "dense LRVB covariance requires K^2 storage: K={dimension} exceeds configured limit {}; use solve_u_columns or retrieve_u_entries",
            self.config.dense_dimension_limit
        );
        let columns = (0..dimension).collect::<Vec<_>>();
        let block = self.solve_u_columns(target, opt_eta, &columns, warm_start)?;
        let mut symmetric = vec![0.0; dimension * dimension];
        for row in 0..dimension {
            for column in 0..dimension {
                symmetric[row * dimension + column] = 0.5
                    * (block.values[row * dimension + column]
                        + block.values[column * dimension + row]);
            }
        }
        let matrix = DMatrix::from_row_slice(dimension, dimension, &symmetric);
        let eigen = SymmetricEigen::new(matrix);
        let minimum_eigenvalue_before_repair = eigen
            .eigenvalues
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let floor = self.config.covariance_eigenvalue_floor.max(0.0);
        let eigenvalues_repaired = eigen
            .eigenvalues
            .iter()
            .filter(|&&value| value < floor)
            .count();
        let repaired_values = eigen.eigenvalues.map(|value| value.max(floor));
        let repaired = &eigen.eigenvectors
            * DMatrix::from_diagonal(&repaired_values)
            * eigen.eigenvectors.transpose();
        let mut values = Vec::with_capacity(dimension * dimension);
        for row in 0..dimension {
            for column in 0..dimension {
                values.push(repaired[(row, column)]);
            }
        }
        Ok(LrvbCovariance {
            dimension,
            values,
            diagnostics: block.diagnostics,
            solves: block.solves,
            minimum_eigenvalue_before_repair,
            eigenvalues_repaired,
        })
    }

    /// Return only requested entries without constructing `K x K` output.
    pub fn retrieve_u_entries(
        &self,
        target: &impl DifferentiableLogDensity,
        opt_eta: &[f64],
        rows: &[usize],
        columns: &[usize],
        warm_start: Option<&mut LrvbWarmStart>,
    ) -> Result<Vec<f64>> {
        ensure!(
            rows.iter().all(|&row| row < target.dimension()),
            "LRVB row is out of bounds"
        );
        let block = self.solve_u_columns(target, opt_eta, columns, warm_start)?;
        let mut values = Vec::with_capacity(rows.len() * columns.len());
        for &row in rows {
            for column in 0..columns.len() {
                values.push(block.values[row * columns.len() + column]);
            }
        }
        Ok(values)
    }

    /// General LRVB covariance `J H^-1 J^T` for an explicit target Jacobian.
    pub fn retrieve_target_covariance(
        &self,
        target: &impl DifferentiableLogDensity,
        opt_eta: &[f64],
        target_jacobian: &[f64],
        target_dimension: usize,
    ) -> Result<LrvbCovariance> {
        let eta_dimension = 2 * target.dimension();
        ensure!(target_dimension > 0, "LRVB target is empty");
        ensure!(
            target_jacobian.len() == target_dimension * eta_dimension,
            "LRVB target Jacobian shape mismatch"
        );
        ensure!(
            target_dimension <= self.config.dense_dimension_limit,
            "dense target covariance exceeds the configured dimension limit"
        );
        let probes = normal_probes(
            target.dimension(),
            self.config.probe_samples,
            self.config.probe_seed,
            true,
        )?;
        let (diagnostics, diagonal) = self.diagnostics_and_diagonal(target, opt_eta, &probes)?;
        ensure!(
            diagnostics.maximum_relative_asymmetry <= self.config.symmetry_tolerance,
            "general LRVB operator is too asymmetric for a symmetric Krylov solve"
        );
        let mut solved = vec![0.0; eta_dimension * target_dimension];
        let mut solves = Vec::with_capacity(target_dimension);
        for column in 0..target_dimension {
            let rhs = (0..eta_dimension)
                .map(|row| target_jacobian[column * eta_dimension + row])
                .collect::<Vec<_>>();
            let report = self.solve(
                |direction| self.apply_elbo_hvp_with_probes(target, opt_eta, direction, &probes),
                &rhs,
                None,
                &diagonal,
                diagnostics.selected_solver,
            )?;
            ensure!(report.converged, "general LRVB solve did not converge");
            for row in 0..eta_dimension {
                solved[row * target_dimension + column] = report.solution[row];
            }
            solves.push(LrvbSolveSummary {
                target_column: column,
                iterations: report.iterations,
                residual_norm: report.residual_norm,
                converged: report.converged,
                breakdown: report.breakdown,
            });
        }
        let mut covariance = vec![0.0; target_dimension * target_dimension];
        for row in 0..target_dimension {
            for column in 0..target_dimension {
                covariance[row * target_dimension + column] = (0..eta_dimension)
                    .map(|coordinate| {
                        target_jacobian[row * eta_dimension + coordinate]
                            * solved[coordinate * target_dimension + column]
                    })
                    .sum();
            }
        }
        for row in 0..target_dimension {
            for column in 0..row {
                let average = 0.5
                    * (covariance[row * target_dimension + column]
                        + covariance[column * target_dimension + row]);
                covariance[row * target_dimension + column] = average;
                covariance[column * target_dimension + row] = average;
            }
        }
        let eigen = SymmetricEigen::new(DMatrix::from_row_slice(
            target_dimension,
            target_dimension,
            &covariance,
        ));
        let minimum = eigen
            .eigenvalues
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let floor = self.config.covariance_eigenvalue_floor.max(0.0);
        let repaired_count = eigen
            .eigenvalues
            .iter()
            .filter(|&&value| value < floor)
            .count();
        let repaired = &eigen.eigenvectors
            * DMatrix::from_diagonal(&eigen.eigenvalues.map(|value| value.max(floor)))
            * eigen.eigenvectors.transpose();
        let mut values = Vec::with_capacity(target_dimension * target_dimension);
        for row in 0..target_dimension {
            for column in 0..target_dimension {
                values.push(repaired[(row, column)]);
            }
        }
        Ok(LrvbCovariance {
            dimension: target_dimension,
            values,
            diagnostics,
            solves,
            minimum_eigenvalue_before_repair: minimum,
            eigenvalues_repaired: repaired_count,
        })
    }
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(&left, &right)| left * right)
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::advi::GaussianLogDensity;

    #[test]
    fn lrvb_restores_correlated_gaussian_covariance() {
        let precision = vec![2.0, 0.7, 0.7, 1.5];
        let target = GaussianLogDensity::new(vec![0.4, -1.2], precision.clone()).unwrap();
        // MFVI optimum: mu=location and variance_i=1/precision_ii.
        let eta = vec![0.4, -1.2, -0.5 * 2.0_f64.ln(), -0.5 * 1.5_f64.ln()];
        let engine = LrvbCovarianceEngine::new(LrvbConfig {
            probe_samples: 16,
            damping: 0.0,
            finite_difference_relative_step: 1e-5,
            krylov_rtol: 1e-10,
            krylov_atol: 1e-12,
            ..Default::default()
        })
        .unwrap();
        let covariance = engine
            .retrieve_corrected_covariance(&target, &eta, None)
            .unwrap();
        let expected = DMatrix::from_row_slice(2, 2, &precision)
            .try_inverse()
            .unwrap();
        for row in 0..2 {
            for column in 0..2 {
                assert!(
                    (covariance.values[row * 2 + column] - expected[(row, column)]).abs() < 2e-5
                );
            }
        }
        assert!(covariance.values[1].abs() > 0.1);
    }

    #[test]
    fn dense_guard_directs_large_targets_to_selected_columns() {
        let target = GaussianLogDensity::new(
            vec![0.0; 3],
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        let engine = LrvbCovarianceEngine::new(LrvbConfig {
            dense_dimension_limit: 2,
            ..Default::default()
        })
        .unwrap();
        assert!(
            engine
                .retrieve_corrected_covariance(&target, &[0.0; 6], None)
                .is_err()
        );
        let entries = engine
            .retrieve_u_entries(&target, &[0.0; 6], &[2], &[2], None)
            .unwrap();
        assert!((entries[0] - 1.0).abs() < 1e-5);
    }
}
