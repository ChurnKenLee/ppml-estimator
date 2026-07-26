//! Mean-field automatic-differentiation variational inference.
//!
//! The target supplies an analytical gradient of its negative log density.  ADVI
//! uses the reparameterization `u = mu + exp(log_std) * epsilon`; the optimizer
//! moments are deliberately kept separate from the actual ELBO gradient so LRVB
//! never mistakes Adam state for a derivative.

use anyhow::{Result, ensure};
use nalgebra::{Cholesky, DMatrix, DVector};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// A differentiable negative log density on an unconstrained Euclidean space.
pub trait DifferentiableLogDensity: Send + Sync {
    fn dimension(&self) -> usize;

    /// Returns `(negative_log_density, gradient)` at `position`.
    fn value_and_gradient(&self, position: &[f64]) -> Result<(f64, Vec<f64>)>;
}

/// A useful exact target for validation, diagnostics, and Python interop.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GaussianLogDensity {
    pub location: Vec<f64>,
    /// Row-major positive-definite precision matrix.
    pub precision: Vec<f64>,
}

impl GaussianLogDensity {
    pub fn new(location: Vec<f64>, precision: Vec<f64>) -> Result<Self> {
        let target = Self {
            location,
            precision,
        };
        target.validate()?;
        Ok(target)
    }

    pub fn from_covariance(location: Vec<f64>, covariance: Vec<f64>) -> Result<Self> {
        let dimension = location.len();
        ensure!(
            covariance.len() == dimension * dimension,
            "covariance shape mismatch"
        );
        let matrix = DMatrix::from_row_slice(dimension, dimension, &covariance);
        let symmetric = 0.5 * (&matrix + matrix.transpose());
        let cholesky = Cholesky::new(symmetric)
            .ok_or_else(|| anyhow::anyhow!("covariance is not positive definite"))?;
        let precision = cholesky.inverse();
        Self::new(location, precision.iter().copied().collect())
    }

    pub fn validate(&self) -> Result<()> {
        let dimension = self.location.len();
        ensure!(dimension > 0, "Gaussian target is empty");
        ensure!(
            self.precision.len() == dimension * dimension,
            "precision shape mismatch"
        );
        ensure!(
            self.location
                .iter()
                .chain(&self.precision)
                .all(|value| value.is_finite()),
            "Gaussian target contains a non-finite value"
        );
        let matrix = DMatrix::from_row_slice(dimension, dimension, &self.precision);
        let asymmetric = (&matrix - matrix.transpose()).amax();
        ensure!(asymmetric <= 1e-10, "precision matrix is not symmetric");
        ensure!(
            Cholesky::new(matrix).is_some(),
            "precision matrix is not positive definite"
        );
        Ok(())
    }
}

impl DifferentiableLogDensity for GaussianLogDensity {
    fn dimension(&self) -> usize {
        self.location.len()
    }

    fn value_and_gradient(&self, position: &[f64]) -> Result<(f64, Vec<f64>)> {
        self.validate()?;
        ensure!(
            position.len() == self.dimension(),
            "position shape mismatch"
        );
        let difference = DVector::from_iterator(
            self.dimension(),
            position
                .iter()
                .zip(&self.location)
                .map(|(&value, &mean)| value - mean),
        );
        let precision =
            DMatrix::from_row_slice(self.dimension(), self.dimension(), &self.precision);
        let gradient = &precision * &difference;
        let value = 0.5 * difference.dot(&gradient);
        Ok((value, gradient.iter().copied().collect()))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct AdviConfig {
    pub max_iterations: usize,
    /// Total Monte Carlo draws. With antithetic sampling this is rounded up to an even number.
    pub samples_per_step: usize,
    pub learning_rate: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
    pub gradient_tolerance: f64,
    pub parameter_tolerance: f64,
    pub patience: usize,
    pub min_log_std: f64,
    pub max_log_std: f64,
    pub antithetic: bool,
    pub seed: u64,
}

impl Default for AdviConfig {
    fn default() -> Self {
        Self {
            max_iterations: 5_000,
            samples_per_step: 16,
            learning_rate: 0.02,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            gradient_tolerance: 1e-5,
            parameter_tolerance: 1e-7,
            patience: 20,
            min_log_std: -20.0,
            max_log_std: 10.0,
            antithetic: true,
            seed: 0xAD71_5EED,
        }
    }
}

impl AdviConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.max_iterations > 0,
            "ADVI max iterations must be positive"
        );
        ensure!(self.samples_per_step > 0, "ADVI needs at least one sample");
        ensure!(
            self.learning_rate.is_finite() && self.learning_rate > 0.0,
            "ADVI learning rate must be positive"
        );
        ensure!(
            (0.0..1.0).contains(&self.beta1) && (0.0..1.0).contains(&self.beta2),
            "invalid Adam decay"
        );
        ensure!(self.epsilon > 0.0, "Adam epsilon must be positive");
        ensure!(
            self.min_log_std < self.max_log_std,
            "invalid log-standard-deviation bounds"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VariationalState {
    pub mu: Vec<f64>,
    pub log_std: Vec<f64>,
    pub adam_m_mu: Vec<f64>,
    pub adam_v_mu: Vec<f64>,
    pub adam_m_log_std: Vec<f64>,
    pub adam_v_log_std: Vec<f64>,
    /// The actual most recently evaluated gradient, not an Adam moment.
    pub last_gradient: Vec<f64>,
    pub iteration: usize,
}

impl VariationalState {
    pub fn new(dimension: usize) -> Self {
        Self {
            mu: vec![0.0; dimension],
            log_std: vec![0.0; dimension],
            adam_m_mu: vec![0.0; dimension],
            adam_v_mu: vec![0.0; dimension],
            adam_m_log_std: vec![0.0; dimension],
            adam_v_log_std: vec![0.0; dimension],
            last_gradient: vec![0.0; 2 * dimension],
            iteration: 0,
        }
    }

    pub fn with_coordinates(mu: Vec<f64>, log_std: Vec<f64>) -> Result<Self> {
        ensure!(
            !mu.is_empty() && mu.len() == log_std.len(),
            "variational coordinate shape mismatch"
        );
        ensure!(
            mu.iter().chain(&log_std).all(|value| value.is_finite()),
            "variational coordinates contain a non-finite value"
        );
        let mut state = Self::new(mu.len());
        state.mu = mu;
        state.log_std = log_std;
        Ok(state)
    }

    pub fn dimension(&self) -> usize {
        self.mu.len()
    }

    pub fn eta(&self) -> Vec<f64> {
        let mut eta = Vec::with_capacity(2 * self.dimension());
        eta.extend_from_slice(&self.mu);
        eta.extend_from_slice(&self.log_std);
        eta
    }

    pub fn validate(&self) -> Result<()> {
        let dimension = self.dimension();
        ensure!(dimension > 0, "variational state is empty");
        for values in [
            &self.log_std,
            &self.adam_m_mu,
            &self.adam_v_mu,
            &self.adam_m_log_std,
            &self.adam_v_log_std,
        ] {
            ensure!(
                values.len() == dimension,
                "variational state shape mismatch"
            );
        }
        ensure!(
            self.last_gradient.len() == 2 * dimension,
            "last-gradient shape mismatch"
        );
        ensure!(
            self.mu
                .iter()
                .chain(&self.log_std)
                .chain(&self.last_gradient)
                .all(|value| value.is_finite()),
            "variational state contains a non-finite value"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdviEvaluation {
    pub negative_elbo: f64,
    pub gradient: Vec<f64>,
    pub gradient_norm: f64,
    pub samples: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdviReport {
    pub state: VariationalState,
    pub iterations: usize,
    pub converged: bool,
    pub negative_elbo: f64,
    pub gradient_norm: f64,
    pub max_parameter_change: f64,
}

/// Generate fixed standard-normal probes. Antithetic pairs make their sample mean exactly zero.
pub fn normal_probes(
    dimension: usize,
    samples: usize,
    seed: u64,
    antithetic: bool,
) -> Result<Vec<Vec<f64>>> {
    ensure!(dimension > 0 && samples > 0, "invalid probe shape");
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    if antithetic {
        let pairs = samples.div_ceil(2);
        let mut output = Vec::with_capacity(2 * pairs);
        for _ in 0..pairs {
            let draw = (0..dimension)
                .map(|_| rng.sample(StandardNormal))
                .collect::<Vec<f64>>();
            output.push(draw.iter().map(|value| -value).collect());
            output.push(draw);
        }
        Ok(output)
    } else {
        Ok((0..samples)
            .map(|_| (0..dimension).map(|_| rng.sample(StandardNormal)).collect())
            .collect())
    }
}

/// Deterministic reparameterized negative-ELBO evaluation for a supplied probe set.
pub fn evaluate_negative_elbo(
    target: &impl DifferentiableLogDensity,
    eta: &[f64],
    probes: &[Vec<f64>],
) -> Result<AdviEvaluation> {
    let dimension = target.dimension();
    ensure!(
        eta.len() == 2 * dimension,
        "eta has length {}, expected {}",
        eta.len(),
        2 * dimension
    );
    ensure!(!probes.is_empty(), "negative ELBO needs at least one probe");
    ensure!(
        eta.iter().all(|value| value.is_finite()),
        "eta contains a non-finite value"
    );
    ensure!(
        probes.iter().all(|probe| {
            probe.len() == dimension && probe.iter().all(|value| value.is_finite())
        }),
        "invalid ADVI probe"
    );
    let mu = &eta[..dimension];
    let log_std = &eta[dimension..];
    let standard_deviation = log_std.iter().map(|value| value.exp()).collect::<Vec<_>>();
    ensure!(
        standard_deviation.iter().all(|value| value.is_finite()),
        "variational scale overflow"
    );

    let evaluations = probes
        .par_iter()
        .map(|probe| {
            let position = (0..dimension)
                .map(|index| mu[index] + standard_deviation[index] * probe[index])
                .collect::<Vec<_>>();
            let (value, gradient_u) = target.value_and_gradient(&position)?;
            ensure!(
                gradient_u.len() == dimension,
                "target returned the wrong gradient length"
            );
            ensure!(
                value.is_finite() && gradient_u.iter().all(|entry| entry.is_finite()),
                "target returned a non-finite evaluation"
            );
            let gradient_log_std = (0..dimension)
                .map(|index| gradient_u[index] * standard_deviation[index] * probe[index] - 1.0)
                .collect::<Vec<_>>();
            // Constants independent of eta are intentionally omitted.
            let negative_elbo = value - log_std.iter().sum::<f64>();
            Ok::<_, anyhow::Error>((negative_elbo, gradient_u, gradient_log_std))
        })
        .collect::<Result<Vec<_>>>()?;

    let scale = 1.0 / evaluations.len() as f64;
    let mut negative_elbo = 0.0;
    let mut gradient = vec![0.0; 2 * dimension];
    for (value, gradient_mu, gradient_log_std) in evaluations {
        negative_elbo += scale * value;
        for index in 0..dimension {
            gradient[index] += scale * gradient_mu[index];
            gradient[dimension + index] += scale * gradient_log_std[index];
        }
    }
    let gradient_norm = gradient
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    ensure!(
        negative_elbo.is_finite() && gradient_norm.is_finite(),
        "negative ELBO evaluation is not finite"
    );
    Ok(AdviEvaluation {
        negative_elbo,
        gradient,
        gradient_norm,
        samples: probes.len(),
    })
}

pub fn fit_advi(
    target: &impl DifferentiableLogDensity,
    initial: Option<VariationalState>,
    config: &AdviConfig,
) -> Result<AdviReport> {
    config.validate()?;
    ensure!(target.dimension() > 0, "ADVI target is empty");
    let mut state = initial.unwrap_or_else(|| VariationalState::new(target.dimension()));
    state.validate()?;
    ensure!(
        state.dimension() == target.dimension(),
        "ADVI state/target dimension mismatch"
    );
    let mut stable_steps = 0usize;
    let mut max_parameter_change = f64::INFINITY;
    let mut final_evaluation = None;
    let mut converged = false;

    for _ in 0..config.max_iterations {
        let probes = normal_probes(
            target.dimension(),
            config.samples_per_step,
            config.seed.wrapping_add(state.iteration as u64),
            config.antithetic,
        )?;
        let eta = state.eta();
        let evaluation = evaluate_negative_elbo(target, &eta, &probes)?;
        state.last_gradient.clone_from(&evaluation.gradient);
        state.iteration += 1;
        let time = state.iteration as i32;
        let mut next_eta = eta.clone();
        for coordinate in 0..target.dimension() {
            let updates = [
                (
                    coordinate,
                    &mut state.adam_m_mu[coordinate],
                    &mut state.adam_v_mu[coordinate],
                ),
                (
                    target.dimension() + coordinate,
                    &mut state.adam_m_log_std[coordinate],
                    &mut state.adam_v_log_std[coordinate],
                ),
            ];
            for (index, moment, second_moment) in updates {
                let gradient = evaluation.gradient[index];
                *moment = config.beta1 * *moment + (1.0 - config.beta1) * gradient;
                *second_moment =
                    config.beta2 * *second_moment + (1.0 - config.beta2) * gradient * gradient;
                let corrected_moment = *moment / (1.0 - config.beta1.powi(time));
                let corrected_second = *second_moment / (1.0 - config.beta2.powi(time));
                next_eta[index] -= config.learning_rate * corrected_moment
                    / (corrected_second.sqrt() + config.epsilon);
            }
        }
        for value in &mut next_eta[target.dimension()..] {
            *value = value.clamp(config.min_log_std, config.max_log_std);
        }
        max_parameter_change = next_eta
            .iter()
            .zip(&eta)
            .map(|(&next, &current)| (next - current).abs())
            .fold(0.0, f64::max);
        state.mu.copy_from_slice(&next_eta[..target.dimension()]);
        state
            .log_std
            .copy_from_slice(&next_eta[target.dimension()..]);

        if evaluation.gradient_norm <= config.gradient_tolerance
            && max_parameter_change <= config.parameter_tolerance
        {
            stable_steps += 1;
        } else {
            stable_steps = 0;
        }
        final_evaluation = Some(evaluation);
        if stable_steps >= config.patience {
            converged = true;
            break;
        }
    }

    // A fixed, larger antithetic probe set gives a reproducible final diagnostic.
    let diagnostic_probes = normal_probes(
        target.dimension(),
        config.samples_per_step.max(32),
        config.seed ^ 0xF1A1_D1A6,
        true,
    )?;
    let diagnostic = evaluate_negative_elbo(target, &state.eta(), &diagnostic_probes)
        .or_else(|_| final_evaluation.ok_or_else(|| anyhow::anyhow!("ADVI did not run")))?;
    state.last_gradient.clone_from(&diagnostic.gradient);
    Ok(AdviReport {
        iterations: state.iteration,
        converged,
        negative_elbo: diagnostic.negative_elbo,
        gradient_norm: diagnostic.gradient_norm,
        max_parameter_change,
        state,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn antithetic_gradient_has_exact_gaussian_mean_block() {
        let target = GaussianLogDensity::new(vec![1.0, -2.0], vec![2.0, 0.6, 0.6, 1.5]).unwrap();
        let eta = vec![1.2, -1.7, -0.3, 0.1];
        let probes = normal_probes(2, 10, 9, true).unwrap();
        let evaluation = evaluate_negative_elbo(&target, &eta, &probes).unwrap();
        assert!((evaluation.gradient[0] - 0.58).abs() < 1e-12);
        assert!((evaluation.gradient[1] - 0.57).abs() < 1e-12);
    }

    #[test]
    fn gaussian_target_rejects_indefinite_precision() {
        assert!(GaussianLogDensity::new(vec![0.0, 0.0], vec![1.0, 2.0, 2.0, 1.0]).is_err());
    }
}
