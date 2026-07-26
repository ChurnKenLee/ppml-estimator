//! Regularized-horseshoe Laplace target for weighted sparse GLMs.
//!
//! The unconstrained hyperparameter layout is exactly
//! `(log(tau), log(c), log(lambda_1), ..., log(lambda_P))`. Conditional on those
//! scales, `beta` has diagonal Gaussian precision
//! `1/(tau^2 lambda_j^2) + 1/c^2`. The marginal target integrates the latent
//! field with a Laplace approximation. Its gradient includes both the direct
//! log-determinant derivative and the mode-dependence term through one adjoint
//! Hessian solve; it does not require one solve per local scale.

use anyhow::{Result, ensure};
use nalgebra::{Cholesky, DMatrix, DVector};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::advi::DifferentiableLogDensity;
use crate::family::{FamilyKind, logistic};
use crate::glm::{
    ElasticNetPenalty, GlmData, GlmFistaConfig, glm_fisher_diagonal, glm_hessian_vector_product,
    glm_smooth_value, solve_glm_fista,
};
use crate::math::{KrylovConfig, preconditioned_conjugate_gradient};
use crate::posterior::{ConditionalLaplaceModel, ConditionalMode, lanczos_matrix_function};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScalePrior {
    /// Half-Cauchy prior on `exp(u)`, including the log-Jacobian.
    HalfCauchy { scale: f64 },
    /// Gaussian prior directly on the log scale.
    LogNormal { mean: f64, standard_deviation: f64 },
}

impl ScalePrior {
    fn value_and_gradient(&self, log_scale: f64) -> Result<(f64, f64)> {
        ensure!(log_scale.is_finite(), "log scale is not finite");
        match *self {
            Self::HalfCauchy { scale } => {
                ensure!(
                    scale.is_finite() && scale > 0.0,
                    "invalid half-Cauchy scale"
                );
                let log_ratio = log_scale - scale.ln();
                // log(1 + exp(2r)) - u, evaluated stably; constants are omitted.
                let twice = 2.0 * log_ratio;
                let log_one_plus = if twice > 0.0 {
                    twice + (-twice).exp().ln_1p()
                } else {
                    twice.exp().ln_1p()
                };
                let probability = logistic(twice);
                Ok((log_one_plus - log_scale, 2.0 * probability - 1.0))
            }
            Self::LogNormal {
                mean,
                standard_deviation,
            } => {
                ensure!(
                    mean.is_finite() && standard_deviation.is_finite() && standard_deviation > 0.0,
                    "invalid log-normal prior"
                );
                let standardized = (log_scale - mean) / standard_deviation;
                Ok((
                    0.5 * standardized * standardized + standard_deviation.ln(),
                    standardized / standard_deviation,
                ))
            }
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct HorseshoeLaplaceConfig {
    pub tau_prior: ScalePrior,
    pub slab_prior: ScalePrior,
    pub local_prior: ScalePrior,
    pub fista: GlmFistaConfig,
    pub trace_probes: usize,
    pub trace_seed: u64,
    pub slq_steps: usize,
    pub exact_trace_limit: usize,
    pub hessian_damping: f64,
    pub cg_rtol: f64,
    pub cg_atol: f64,
    pub cg_max_steps: usize,
    pub max_abs_log_scale: f64,
}

impl Default for HorseshoeLaplaceConfig {
    fn default() -> Self {
        Self {
            tau_prior: ScalePrior::HalfCauchy { scale: 0.1 },
            slab_prior: ScalePrior::HalfCauchy { scale: 1.0 },
            local_prior: ScalePrior::HalfCauchy { scale: 1.0 },
            fista: GlmFistaConfig::default(),
            trace_probes: 8,
            trace_seed: 0xA11C_E5E1,
            slq_steps: 40,
            exact_trace_limit: 384,
            hessian_damping: 1e-8,
            cg_rtol: 1e-7,
            cg_atol: 1e-9,
            cg_max_steps: 500,
            max_abs_log_scale: 40.0,
        }
    }
}

impl HorseshoeLaplaceConfig {
    fn validate(&self) -> Result<()> {
        let _ = self.tau_prior.value_and_gradient(0.0)?;
        let _ = self.slab_prior.value_and_gradient(0.0)?;
        let _ = self.local_prior.value_and_gradient(0.0)?;
        ensure!(
            self.trace_probes > 0,
            "Laplace trace estimator needs probes"
        );
        ensure!(self.slq_steps > 0, "SLQ needs at least one step");
        ensure!(
            self.hessian_damping >= 0.0 && self.hessian_damping.is_finite(),
            "invalid Hessian damping"
        );
        ensure!(
            self.cg_max_steps > 0 && self.cg_rtol >= 0.0 && self.cg_atol >= 0.0,
            "invalid Laplace CG configuration"
        );
        ensure!(
            self.max_abs_log_scale > 0.0 && self.max_abs_log_scale.is_finite(),
            "invalid log-scale bound"
        );
        Ok(())
    }

    fn cg_config(&self) -> KrylovConfig {
        KrylovConfig {
            rtol: self.cg_rtol,
            atol: self.cg_atol,
            max_steps: self.cg_max_steps,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LaplaceTargetDiagnostics {
    pub hyper_dimension: usize,
    pub latent_dimension: usize,
    pub mode_iterations: usize,
    pub mode_converged: bool,
    pub trace_probes: usize,
    pub used_exact_trace: bool,
    pub log_determinant: f64,
    pub minimum_inverse_diagonal_estimate: f64,
    pub adjoint_iterations: usize,
    pub adjoint_residual_norm: f64,
}

#[derive(Clone, Debug)]
struct HyperScales {
    precision: Vec<f64>,
    global_components: Vec<f64>,
    slab_component: f64,
}

#[derive(Clone, Debug)]
struct TraceStatistics {
    inverse_diagonal: Vec<f64>,
    leverage: Vec<f64>,
    log_determinant: f64,
    exact: bool,
}

/// A complete `K=P+2` differentiable Laplace target for the scalar GLM families.
#[derive(Clone, Debug)]
pub struct RegularizedHorseshoeGlmTarget {
    pub family: FamilyKind,
    pub data: GlmData,
    pub config: HorseshoeLaplaceConfig,
}

impl RegularizedHorseshoeGlmTarget {
    pub fn new(family: FamilyKind, data: GlmData, config: HorseshoeLaplaceConfig) -> Result<Self> {
        ensure!(
            family.is_scalar(),
            "horseshoe target requires a scalar GLM family"
        );
        data.validate(family)?;
        config.validate()?;
        Ok(Self {
            family,
            data,
            config,
        })
    }

    pub fn hyper_dimension(&self) -> usize {
        self.data.design.ncols + 2
    }

    pub fn latent_dimension(&self) -> usize {
        self.data.design.ncols
    }

    fn scales(&self, unconstrained: &[f64]) -> Result<HyperScales> {
        ensure!(
            unconstrained.len() == self.hyper_dimension(),
            "horseshoe hyperparameter shape mismatch"
        );
        ensure!(
            unconstrained
                .iter()
                .all(|value| { value.is_finite() && value.abs() <= self.config.max_abs_log_scale }),
            "horseshoe log scale is outside the configured stable range"
        );
        let slab_component = (-2.0 * unconstrained[1]).exp();
        let global_components = unconstrained[2..]
            .iter()
            .map(|&local| (-2.0 * (unconstrained[0] + local)).exp())
            .collect::<Vec<_>>();
        let precision = global_components
            .iter()
            .map(|&component| component + slab_component)
            .collect::<Vec<_>>();
        ensure!(
            precision
                .iter()
                .all(|value| value.is_finite() && *value > 0.0),
            "horseshoe precision overflow"
        );
        Ok(HyperScales {
            precision,
            global_components,
            slab_component,
        })
    }

    fn penalty(&self, scales: &HyperScales) -> ElasticNetPenalty {
        let weight_sum = self.data.weight_sum();
        ElasticNetPenalty {
            l1: vec![0.0; self.latent_dimension()],
            // The GLM core uses a weighted-mean likelihood and `l2 * beta^2`.
            // This scaling gives the sum-likelihood posterior mode.
            l2: scales
                .precision
                .iter()
                .map(|value| 0.5 * value / weight_sum)
                .collect(),
        }
    }

    fn solve_mode(
        &self,
        unconstrained: &[f64],
        warm_start: Option<&[f64]>,
    ) -> Result<(crate::glm::GlmFit, HyperScales, ElasticNetPenalty)> {
        let scales = self.scales(unconstrained)?;
        let penalty = self.penalty(&scales);
        let fit = solve_glm_fista(
            self.family,
            &self.data,
            &penalty,
            &self.config.fista,
            warm_start,
        )?;
        Ok((fit, scales, penalty))
    }

    fn hessian_product(
        &self,
        coefficients: &[f64],
        penalty: &ElasticNetPenalty,
        vector: &[f64],
    ) -> Result<Vec<f64>> {
        let mut output =
            glm_hessian_vector_product(coefficients, self.family, &self.data, penalty, vector)?;
        let weight_sum = self.data.weight_sum();
        for (value, &direction) in output.iter_mut().zip(vector) {
            *value = weight_sum * *value + self.config.hessian_damping * direction;
        }
        Ok(output)
    }

    fn hessian_diagonal(
        &self,
        coefficients: &[f64],
        penalty: &ElasticNetPenalty,
    ) -> Result<Vec<f64>> {
        let weight_sum = self.data.weight_sum();
        Ok(
            glm_fisher_diagonal(coefficients, self.family, &self.data, penalty)?
                .into_iter()
                .map(|value| {
                    (weight_sum * value + self.config.hessian_damping)
                        .max(self.config.hessian_damping.max(1e-12))
                })
                .collect(),
        )
    }

    fn dense_hessian(
        &self,
        coefficients: &[f64],
        penalty: &ElasticNetPenalty,
    ) -> Result<DMatrix<f64>> {
        let parameters = self.latent_dimension();
        let mut hessian = DMatrix::zeros(parameters, parameters);
        for column in 0..parameters {
            let mut basis = vec![0.0; parameters];
            basis[column] = 1.0;
            let applied = self.hessian_product(coefficients, penalty, &basis)?;
            for row in 0..parameters {
                hessian[(row, column)] = applied[row];
            }
        }
        Ok(0.5 * (&hessian + hessian.transpose()))
    }

    fn trace_statistics(
        &self,
        coefficients: &[f64],
        penalty: &ElasticNetPenalty,
    ) -> Result<TraceStatistics> {
        let parameters = self.latent_dimension();
        if parameters <= self.config.exact_trace_limit {
            let hessian = self.dense_hessian(coefficients, penalty)?;
            let cholesky = Cholesky::new(hessian)
                .ok_or_else(|| anyhow::anyhow!("conditional Hessian is not positive definite"))?;
            let log_determinant = 2.0
                * cholesky
                    .l()
                    .diagonal()
                    .iter()
                    .map(|value| value.ln())
                    .sum::<f64>();
            let inverse = cholesky.inverse();
            let inverse_diagonal = inverse.diagonal().iter().copied().collect::<Vec<_>>();
            let leverage = (0..self.data.design.nrows)
                .into_par_iter()
                .map(|row| {
                    let design_row = DVector::from_vec(self.data.design.dense_row(row));
                    design_row.dot(&(&inverse * &design_row))
                })
                .collect();
            return Ok(TraceStatistics {
                inverse_diagonal,
                leverage,
                log_determinant,
                exact: true,
            });
        }

        let diagonal = self.hessian_diagonal(coefficients, penalty)?;
        let operator = |vector: &[f64]| self.hessian_product(coefficients, penalty, vector);
        let mut inverse_diagonal = vec![0.0; parameters];
        let mut leverage = vec![0.0; self.data.design.nrows];
        let mut log_determinant = 0.0;
        let mut rng = ChaCha8Rng::seed_from_u64(self.config.trace_seed);
        for _ in 0..self.config.trace_probes {
            let probe = (0..parameters)
                .map(|_| if rng.random_bool(0.5) { 1.0 } else { -1.0 })
                .collect::<Vec<_>>();
            let report = preconditioned_conjugate_gradient(
                |direction| operator(direction).unwrap_or_else(|_| vec![f64::NAN; parameters]),
                &probe,
                None,
                &diagonal,
                self.config.cg_config(),
            );
            ensure!(
                report.converged && report.solution.iter().all(|value| value.is_finite()),
                "Laplace trace solve did not converge: residual={:.3e}",
                report.residual_norm
            );
            for parameter in 0..parameters {
                inverse_diagonal[parameter] +=
                    probe[parameter] * report.solution[parameter] / self.config.trace_probes as f64;
            }
            for (row, value) in leverage.iter_mut().enumerate() {
                *value += self.data.design.row_dot(row, &probe)
                    * self.data.design.row_dot(row, &report.solution)
                    / self.config.trace_probes as f64;
            }
            let log_applied = lanczos_matrix_function(
                &probe,
                self.config.slq_steps.min(parameters),
                self.config.hessian_damping.max(1e-12),
                operator,
                f64::ln,
            )?;
            log_determinant += dot(&probe, &log_applied) / self.config.trace_probes as f64;
        }
        Ok(TraceStatistics {
            inverse_diagonal,
            leverage,
            log_determinant,
            exact: false,
        })
    }

    fn curvature_derivative(&self, eta: f64, trials: f64) -> f64 {
        match self.family {
            FamilyKind::Gaussian => 0.0,
            FamilyKind::Poisson => eta.clamp(-745.0, 700.0).exp(),
            FamilyKind::Bernoulli => {
                let probability = logistic(eta);
                probability * (1.0 - probability) * (1.0 - 2.0 * probability)
            }
            FamilyKind::Binomial => {
                let probability = logistic(eta);
                trials * probability * (1.0 - probability) * (1.0 - 2.0 * probability)
            }
            FamilyKind::Multinomial => unreachable!("validated scalar family"),
        }
    }

    pub fn value_gradient_and_diagnostics(
        &self,
        unconstrained: &[f64],
    ) -> Result<(f64, Vec<f64>, LaplaceTargetDiagnostics)> {
        let (fit, scales, penalty) = self.solve_mode(unconstrained, None)?;
        let coefficients = &fit.model.coefficients;
        let trace = self.trace_statistics(coefficients, &penalty)?;
        let parameters = self.latent_dimension();

        // Derivative of 0.5 log|H| with respect to beta.
        let logdet_beta_gradient = (0..self.data.design.nrows)
            .into_par_iter()
            .fold(
                || vec![0.0; parameters],
                |mut local, row| {
                    let eta = self.data.design.row_dot(row, coefficients) + self.data.offset(row);
                    let factor = 0.5
                        * self.data.weight(row)
                        * self.curvature_derivative(eta, self.data.trial(row))
                        * trace.leverage[row];
                    for position in self.data.design.row_range(row) {
                        local[self.data.design.column_indices[position]] +=
                            factor * self.data.design.values[position];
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
        let diagonal = self.hessian_diagonal(coefficients, &penalty)?;
        let adjoint_report = preconditioned_conjugate_gradient(
            |direction| {
                self.hessian_product(coefficients, &penalty, direction)
                    .unwrap_or_else(|_| vec![f64::NAN; parameters])
            },
            &logdet_beta_gradient,
            None,
            &diagonal,
            self.config.cg_config(),
        );
        ensure!(
            adjoint_report.converged
                && adjoint_report
                    .solution
                    .iter()
                    .all(|value| value.is_finite()),
            "Laplace adjoint solve did not converge: residual={:.3e}",
            adjoint_report.residual_norm
        );

        let bracket = (0..parameters)
            .map(|parameter| {
                0.5 * (coefficients[parameter] * coefficients[parameter]
                    + trace.inverse_diagonal[parameter])
                    - coefficients[parameter] * adjoint_report.solution[parameter]
            })
            .collect::<Vec<_>>();
        let mut gradient = vec![0.0; self.hyper_dimension()];
        gradient[0] = scales
            .global_components
            .iter()
            .zip(&bracket)
            .map(|(&component, &value)| -2.0 * component * value)
            .sum();
        gradient[1] = bracket
            .iter()
            .map(|&value| -2.0 * scales.slab_component * value)
            .sum();
        for parameter in 0..parameters {
            gradient[2 + parameter] =
                -2.0 * scales.global_components[parameter] * bracket[parameter];
        }

        let (mut hyper_prior, tau_gradient) =
            self.config.tau_prior.value_and_gradient(unconstrained[0])?;
        gradient[0] += tau_gradient;
        let (slab_value, slab_gradient) = self
            .config
            .slab_prior
            .value_and_gradient(unconstrained[1])?;
        hyper_prior += slab_value;
        gradient[1] += slab_gradient;
        for parameter in 0..parameters {
            let (value, derivative) = self
                .config
                .local_prior
                .value_and_gradient(unconstrained[2 + parameter])?;
            hyper_prior += value;
            gradient[2 + parameter] += derivative;
        }

        let conditional_objective = self.data.weight_sum()
            * glm_smooth_value(coefficients, self.family, &self.data, &penalty)?;
        let value = conditional_objective + 0.5 * trace.log_determinant + hyper_prior;
        ensure!(
            value.is_finite() && gradient.iter().all(|entry| entry.is_finite()),
            "Laplace target returned a non-finite value"
        );
        let minimum_inverse_diagonal_estimate = trace
            .inverse_diagonal
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        Ok((
            value,
            gradient,
            LaplaceTargetDiagnostics {
                hyper_dimension: self.hyper_dimension(),
                latent_dimension: parameters,
                mode_iterations: fit.iterations,
                mode_converged: fit.converged,
                trace_probes: if trace.exact {
                    0
                } else {
                    self.config.trace_probes
                },
                used_exact_trace: trace.exact,
                log_determinant: trace.log_determinant,
                minimum_inverse_diagonal_estimate,
                adjoint_iterations: adjoint_report.iterations,
                adjoint_residual_norm: adjoint_report.residual_norm,
            },
        ))
    }
}

impl DifferentiableLogDensity for RegularizedHorseshoeGlmTarget {
    fn dimension(&self) -> usize {
        self.hyper_dimension()
    }

    fn value_and_gradient(&self, position: &[f64]) -> Result<(f64, Vec<f64>)> {
        let (value, gradient, _) = self.value_gradient_and_diagnostics(position)?;
        Ok((value, gradient))
    }
}

impl ConditionalLaplaceModel for RegularizedHorseshoeGlmTarget {
    fn hyper_dimension(&self) -> usize {
        self.hyper_dimension()
    }

    fn latent_dimension(&self) -> usize {
        self.latent_dimension()
    }

    fn solve_latent_mode(
        &self,
        unconstrained_hyperparameters: &[f64],
        warm_start: Option<&[f64]>,
    ) -> Result<ConditionalMode> {
        let (fit, _, _) = self.solve_mode(unconstrained_hyperparameters, warm_start)?;
        Ok(ConditionalMode {
            active: vec![true; self.latent_dimension()],
            values: fit.model.coefficients,
            converged: fit.converged,
            iterations: fit.iterations,
        })
    }

    fn latent_hessian_vector_product(
        &self,
        unconstrained_hyperparameters: &[f64],
        mode: &[f64],
        vector: &[f64],
    ) -> Result<Vec<f64>> {
        let scales = self.scales(unconstrained_hyperparameters)?;
        let penalty = self.penalty(&scales);
        self.hessian_product(mode, &penalty, vector)
    }

    fn latent_hessian_diagonal(
        &self,
        unconstrained_hyperparameters: &[f64],
        mode: &[f64],
    ) -> Result<Vec<f64>> {
        let scales = self.scales(unconstrained_hyperparameters)?;
        let penalty = self.penalty(&scales);
        self.hessian_diagonal(mode, &penalty)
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
    use crate::glm::SparseDesign;

    fn gaussian_fixture() -> GlmData {
        let design = SparseDesign::from_dense(
            vec![1.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 2.0],
            4,
            2,
            vec!["intercept".into(), "x".into()],
            0.0,
        )
        .unwrap();
        GlmData {
            design,
            y: vec![0.1, 0.9, 2.0, 2.8],
            weights: None,
            frequency_weights: None,
            offsets: None,
            trials: None,
            cluster_ids: None,
        }
    }

    fn family_fixture(family: FamilyKind) -> GlmData {
        let mut data = gaussian_fixture();
        match family {
            FamilyKind::Poisson => data.y = vec![0.0, 1.0, 2.0, 4.0],
            FamilyKind::Bernoulli => data.y = vec![0.1, 0.35, 0.7, 0.9],
            FamilyKind::Binomial => {
                data.y = vec![0.0, 1.0, 1.0, 2.0];
                data.trials = Some(vec![2.0; 4]);
            }
            FamilyKind::Gaussian => {}
            FamilyKind::Multinomial => unreachable!(),
        }
        data
    }

    #[test]
    fn laplace_hyper_gradient_matches_finite_difference_for_gaussian() {
        let target = RegularizedHorseshoeGlmTarget::new(
            FamilyKind::Gaussian,
            gaussian_fixture(),
            HorseshoeLaplaceConfig {
                exact_trace_limit: 16,
                hessian_damping: 1e-9,
                fista: GlmFistaConfig {
                    tolerance: 1e-11,
                    max_iterations: 5_000,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        let u = vec![-1.0, 0.2, 0.1, -0.3];
        let (_, gradient) = target.value_and_gradient(&u).unwrap();
        let step = 2e-5;
        for coordinate in 0..u.len() {
            let mut plus = u.clone();
            let mut minus = u.clone();
            plus[coordinate] += step;
            minus[coordinate] -= step;
            let numeric = (target.value_and_gradient(&plus).unwrap().0
                - target.value_and_gradient(&minus).unwrap().0)
                / (2.0 * step);
            assert!(
                (gradient[coordinate] - numeric).abs() < 2e-4,
                "coordinate {coordinate}: analytic={}, numeric={numeric}",
                gradient[coordinate]
            );
        }
    }

    #[test]
    fn conditional_layout_is_p_plus_two() {
        let target = RegularizedHorseshoeGlmTarget::new(
            FamilyKind::Gaussian,
            gaussian_fixture(),
            HorseshoeLaplaceConfig::default(),
        )
        .unwrap();
        assert_eq!(target.latent_dimension(), 2);
        assert_eq!(target.hyper_dimension(), 4);
        let mode = target
            .solve_latent_mode(&[-1.0, 0.0, 0.0, 0.0], None)
            .unwrap();
        assert_eq!(mode.values.len(), 2);
        assert!(mode.active.iter().all(|value| *value));
    }

    #[test]
    fn nonlinear_laplace_gradients_match_finite_differences() {
        for family in [
            FamilyKind::Poisson,
            FamilyKind::Bernoulli,
            FamilyKind::Binomial,
        ] {
            let target = RegularizedHorseshoeGlmTarget::new(
                family,
                family_fixture(family),
                HorseshoeLaplaceConfig {
                    exact_trace_limit: 16,
                    hessian_damping: 1e-9,
                    fista: GlmFistaConfig {
                        tolerance: 2e-10,
                        max_iterations: 5_000,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .unwrap();
            let u = vec![-1.0, 0.2, 0.1, -0.3];
            let (_, gradient) = target.value_and_gradient(&u).unwrap();
            let step = 2e-5;
            for coordinate in [0, 2] {
                let mut plus = u.clone();
                let mut minus = u.clone();
                plus[coordinate] += step;
                minus[coordinate] -= step;
                let numeric = (target.value_and_gradient(&plus).unwrap().0
                    - target.value_and_gradient(&minus).unwrap().0)
                    / (2.0 * step);
                assert!(
                    (gradient[coordinate] - numeric).abs() < 8e-4,
                    "{family:?} coordinate {coordinate}: analytic={}, numeric={numeric}",
                    gradient[coordinate]
                );
            }
        }
    }
}
