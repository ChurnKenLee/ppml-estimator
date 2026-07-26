//! Independent simulation from an LRVB-corrected, conditional-Laplace mixture.
//!
//! This is an approximation to the Bayesian posterior, not an exact posterior
//! sampler. Small active sets use a dense Cholesky factor. Large active sets use
//! preconditioned Lanczos to apply `H^(-1/2)`; solving `H x = z` would be wrong
//! because it produces covariance `H^(-2)`.

use anyhow::{Result, ensure};
use nalgebra::{Cholesky, DMatrix, DVector, SymmetricEigen};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;
use serde::{Deserialize, Serialize};

use crate::lrvb::LrvbCovariance;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConditionalMode {
    pub values: Vec<f64>,
    /// Inactive nonsmooth coefficients are held at their mode rather than given a
    /// spurious Gaussian variance.
    pub active: Vec<bool>,
    pub converged: bool,
    pub iterations: usize,
}

/// Model-specific bridge between hyperparameters and a conditional Laplace mode.
pub trait ConditionalLaplaceModel: Send + Sync {
    fn hyper_dimension(&self) -> usize;
    fn latent_dimension(&self) -> usize;

    fn solve_latent_mode(
        &self,
        unconstrained_hyperparameters: &[f64],
        warm_start: Option<&[f64]>,
    ) -> Result<ConditionalMode>;

    fn latent_hessian_vector_product(
        &self,
        unconstrained_hyperparameters: &[f64],
        mode: &[f64],
        vector: &[f64],
    ) -> Result<Vec<f64>>;

    fn latent_hessian_diagonal(
        &self,
        unconstrained_hyperparameters: &[f64],
        mode: &[f64],
    ) -> Result<Vec<f64>>;

    /// Default mapping for the requested log-scale parameterization.
    fn natural_hyperparameters(&self, unconstrained: &[f64]) -> Result<Vec<f64>> {
        let natural = unconstrained
            .iter()
            .map(|value| value.exp())
            .collect::<Vec<_>>();
        ensure!(
            natural.iter().all(|value| value.is_finite()),
            "natural-scale hyperparameter overflow"
        );
        Ok(natural)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PosteriorSamplerConfig {
    pub seed: u64,
    pub dense_latent_limit: usize,
    pub lanczos_steps: usize,
    pub hessian_eigenvalue_floor: f64,
    pub cholesky_initial_jitter: f64,
    pub cholesky_max_attempts: usize,
}

impl Default for PosteriorSamplerConfig {
    fn default() -> Self {
        Self {
            seed: 0x5057_E710,
            dense_latent_limit: 1_024,
            lanczos_steps: 80,
            hessian_eigenvalue_floor: 1e-10,
            cholesky_initial_jitter: 1e-12,
            cholesky_max_attempts: 8,
        }
    }
}

impl PosteriorSamplerConfig {
    fn validate(&self) -> Result<()> {
        ensure!(self.lanczos_steps > 0, "Lanczos steps must be positive");
        ensure!(
            self.hessian_eigenvalue_floor > 0.0,
            "Hessian eigenvalue floor must be positive"
        );
        ensure!(
            self.cholesky_initial_jitter >= 0.0 && self.cholesky_max_attempts > 0,
            "invalid Cholesky repair configuration"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PosteriorDraw {
    pub unconstrained_hyperparameters: Vec<f64>,
    pub natural_hyperparameters: Vec<f64>,
    pub latent_mode: Vec<f64>,
    pub latent_parameters: Vec<f64>,
    pub active_parameters: usize,
    pub conditional_mode_converged: bool,
    pub conditional_mode_iterations: usize,
    pub used_lanczos: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PosteriorSample {
    pub draws: Vec<PosteriorDraw>,
    pub hyper_dimension: usize,
    pub latent_dimension: usize,
    pub hyper_covariance_jitter: f64,
    pub lanczos_draws: usize,
}

pub struct JointPosteriorSampler<'a, M: ConditionalLaplaceModel> {
    model: &'a M,
    mean: Vec<f64>,
    hyper_cholesky: DMatrix<f64>,
    config: PosteriorSamplerConfig,
    rng: ChaCha8Rng,
    warm_mode: Option<Vec<f64>>,
    hyper_covariance_jitter: f64,
}

impl<'a, M: ConditionalLaplaceModel> JointPosteriorSampler<'a, M> {
    pub fn new(
        model: &'a M,
        mean: Vec<f64>,
        covariance: &LrvbCovariance,
        config: PosteriorSamplerConfig,
    ) -> Result<Self> {
        config.validate()?;
        ensure!(
            mean.len() == model.hyper_dimension(),
            "posterior mean/model hyper-dimension mismatch"
        );
        ensure!(
            covariance.dimension == model.hyper_dimension()
                && covariance.values.len() == covariance.dimension * covariance.dimension,
            "posterior covariance shape mismatch"
        );
        ensure!(
            mean.iter()
                .chain(&covariance.values)
                .all(|value| value.is_finite()),
            "posterior hyperparameters contain a non-finite value"
        );
        let matrix = DMatrix::from_row_slice(
            covariance.dimension,
            covariance.dimension,
            &covariance.values,
        );
        let symmetric = 0.5 * (&matrix + matrix.transpose());
        let (hyper_cholesky, hyper_covariance_jitter) = cholesky_with_jitter(
            &symmetric,
            config.cholesky_initial_jitter,
            config.cholesky_max_attempts,
        )?;
        let seed = config.seed;
        Ok(Self {
            model,
            mean,
            hyper_cholesky,
            config,
            rng: ChaCha8Rng::seed_from_u64(seed),
            warm_mode: None,
            hyper_covariance_jitter,
        })
    }

    pub fn set_warm_mode(&mut self, mode: Option<Vec<f64>>) -> Result<()> {
        ensure!(
            mode.as_ref()
                .is_none_or(|values| values.len() == self.model.latent_dimension()),
            "posterior warm-mode shape mismatch"
        );
        self.warm_mode = mode;
        Ok(())
    }

    pub fn draw(&mut self) -> Result<PosteriorDraw> {
        let hyper_standard = DVector::from_iterator(
            self.model.hyper_dimension(),
            (0..self.model.hyper_dimension()).map(|_| self.rng.sample(StandardNormal)),
        );
        let unconstrained =
            DVector::from_column_slice(&self.mean) + &self.hyper_cholesky * hyper_standard;
        let unconstrained = unconstrained.iter().copied().collect::<Vec<_>>();
        let natural = self.model.natural_hyperparameters(&unconstrained)?;
        let mode = self
            .model
            .solve_latent_mode(&unconstrained, self.warm_mode.as_deref())?;
        ensure!(
            mode.values.len() == self.model.latent_dimension()
                && mode.active.len() == self.model.latent_dimension(),
            "conditional mode shape mismatch"
        );
        ensure!(
            mode.values.iter().all(|value| value.is_finite()),
            "conditional mode contains a non-finite value"
        );
        self.warm_mode = Some(mode.values.clone());
        let active = mode
            .active
            .iter()
            .enumerate()
            .filter_map(|(index, &is_active)| is_active.then_some(index))
            .collect::<Vec<_>>();
        let (perturbation, used_lanczos) = if active.is_empty() {
            (vec![0.0; self.model.latent_dimension()], false)
        } else if active.len() <= self.config.dense_latent_limit {
            (
                self.dense_latent_perturbation(&unconstrained, &mode.values, &active)?,
                false,
            )
        } else {
            (
                self.lanczos_latent_perturbation(&unconstrained, &mode.values, &active)?,
                true,
            )
        };
        let latent_parameters = mode
            .values
            .iter()
            .zip(perturbation)
            .map(|(&center, noise)| center + noise)
            .collect::<Vec<_>>();
        Ok(PosteriorDraw {
            unconstrained_hyperparameters: unconstrained,
            natural_hyperparameters: natural,
            latent_mode: mode.values,
            latent_parameters,
            active_parameters: active.len(),
            conditional_mode_converged: mode.converged,
            conditional_mode_iterations: mode.iterations,
            used_lanczos,
        })
    }

    pub fn draw_many(&mut self, draws: usize) -> Result<PosteriorSample> {
        ensure!(draws > 0, "posterior sample count must be positive");
        let mut output = Vec::with_capacity(draws);
        let mut lanczos_draws = 0;
        for _ in 0..draws {
            let draw = self.draw()?;
            lanczos_draws += usize::from(draw.used_lanczos);
            output.push(draw);
        }
        Ok(PosteriorSample {
            draws: output,
            hyper_dimension: self.model.hyper_dimension(),
            latent_dimension: self.model.latent_dimension(),
            hyper_covariance_jitter: self.hyper_covariance_jitter,
            lanczos_draws,
        })
    }

    fn dense_latent_perturbation(
        &mut self,
        hyperparameters: &[f64],
        mode: &[f64],
        active: &[usize],
    ) -> Result<Vec<f64>> {
        let latent_dimension = self.model.latent_dimension();
        let active_dimension = active.len();
        let mut hessian = DMatrix::<f64>::zeros(active_dimension, active_dimension);
        for (column, &latent_column) in active.iter().enumerate() {
            let mut basis = vec![0.0; latent_dimension];
            basis[latent_column] = 1.0;
            let applied =
                self.model
                    .latent_hessian_vector_product(hyperparameters, mode, &basis)?;
            ensure!(
                applied.len() == latent_dimension,
                "latent HVP shape mismatch"
            );
            for (row, &latent_row) in active.iter().enumerate() {
                hessian[(row, column)] = applied[latent_row];
            }
        }
        hessian = 0.5 * (&hessian + hessian.transpose());
        let (cholesky, _) = cholesky_with_jitter(
            &hessian,
            self.config.cholesky_initial_jitter,
            self.config.cholesky_max_attempts,
        )?;
        let standard = DVector::from_iterator(
            active_dimension,
            (0..active_dimension).map(|_| self.rng.sample(StandardNormal)),
        );
        // H=L L^T, so L^{-T} z has covariance H^{-1}.
        let active_noise = cholesky
            .transpose()
            .solve_upper_triangular(&standard)
            .ok_or_else(|| anyhow::anyhow!("latent Cholesky triangular solve failed"))?;
        let mut output = vec![0.0; latent_dimension];
        for (position, &latent_index) in active.iter().enumerate() {
            output[latent_index] = active_noise[position];
        }
        Ok(output)
    }

    fn lanczos_latent_perturbation(
        &mut self,
        hyperparameters: &[f64],
        mode: &[f64],
        active: &[usize],
    ) -> Result<Vec<f64>> {
        let latent_dimension = self.model.latent_dimension();
        let diagonal_full = self.model.latent_hessian_diagonal(hyperparameters, mode)?;
        ensure!(
            diagonal_full.len() == latent_dimension,
            "latent Hessian diagonal shape mismatch"
        );
        let diagonal = active
            .iter()
            .map(|&index| diagonal_full[index].max(self.config.hessian_eigenvalue_floor))
            .collect::<Vec<_>>();
        let inverse_sqrt = diagonal
            .iter()
            .map(|value| value.sqrt().recip())
            .collect::<Vec<_>>();
        let standard = (0..active.len())
            .map(|_| self.rng.sample(StandardNormal))
            .collect::<Vec<f64>>();
        let apply_preconditioned = |vector: &[f64]| -> Result<Vec<f64>> {
            let mut full = vec![0.0; latent_dimension];
            for (position, &latent_index) in active.iter().enumerate() {
                full[latent_index] = inverse_sqrt[position] * vector[position];
            }
            let applied = self
                .model
                .latent_hessian_vector_product(hyperparameters, mode, &full)?;
            Ok(active
                .iter()
                .enumerate()
                .map(|(position, &latent_index)| inverse_sqrt[position] * applied[latent_index])
                .collect())
        };
        let transformed = lanczos_matrix_function(
            &standard,
            self.config.lanczos_steps.min(active.len()),
            self.config.hessian_eigenvalue_floor,
            apply_preconditioned,
            |eigenvalue| eigenvalue.sqrt().recip(),
        )?;
        let mut output = vec![0.0; latent_dimension];
        for (position, &latent_index) in active.iter().enumerate() {
            output[latent_index] = inverse_sqrt[position] * transformed[position];
        }
        Ok(output)
    }
}

pub fn sample_joint_posterior<M: ConditionalLaplaceModel>(
    model: &M,
    variational_mean: Vec<f64>,
    covariance: &LrvbCovariance,
    draws: usize,
    config: PosteriorSamplerConfig,
) -> Result<PosteriorSample> {
    JointPosteriorSampler::new(model, variational_mean, covariance, config)?.draw_many(draws)
}

fn cholesky_with_jitter(
    matrix: &DMatrix<f64>,
    initial_jitter: f64,
    attempts: usize,
) -> Result<(DMatrix<f64>, f64)> {
    ensure!(matrix.is_square(), "Cholesky matrix must be square");
    let mut jitter = 0.0;
    for attempt in 0..attempts {
        let mut candidate = matrix.clone();
        if jitter > 0.0 {
            for index in 0..candidate.nrows() {
                candidate[(index, index)] += jitter;
            }
        }
        if let Some(cholesky) = Cholesky::new(candidate) {
            return Ok((cholesky.l(), jitter));
        }
        jitter = if attempt == 0 {
            initial_jitter.max(1e-12)
        } else {
            10.0 * jitter
        };
    }
    Err(anyhow::anyhow!(
        "matrix remained non-positive-definite after {attempts} Cholesky attempts"
    ))
}

/// Approximate `f(A) vector` for a symmetric positive-definite matrix-free operator.
pub(crate) fn lanczos_matrix_function(
    vector: &[f64],
    steps: usize,
    eigenvalue_floor: f64,
    operator: impl Fn(&[f64]) -> Result<Vec<f64>>,
    function: impl Fn(f64) -> f64,
) -> Result<Vec<f64>> {
    ensure!(!vector.is_empty() && steps > 0, "invalid Lanczos input");
    let norm = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
    if norm == 0.0 {
        return Ok(vec![0.0; vector.len()]);
    }
    let mut q = vector.iter().map(|value| value / norm).collect::<Vec<_>>();
    let mut q_previous = vec![0.0; vector.len()];
    let mut basis = Vec::with_capacity(steps);
    let mut alpha = Vec::with_capacity(steps);
    let mut off_diagonal = Vec::with_capacity(steps.saturating_sub(1));
    let mut previous_beta = 0.0;
    for step in 0..steps {
        basis.push(q.clone());
        let mut applied = operator(&q)?;
        ensure!(
            applied.len() == vector.len(),
            "Lanczos operator shape mismatch"
        );
        if step > 0 {
            for index in 0..vector.len() {
                applied[index] -= previous_beta * q_previous[index];
            }
        }
        let diagonal = dot(&q, &applied);
        alpha.push(diagonal);
        for index in 0..vector.len() {
            applied[index] -= diagonal * q[index];
        }
        // One full reorthogonalization pass is cheap relative to a model HVP and
        // substantially stabilizes long posterior runs.
        for old in &basis {
            let projection = dot(old, &applied);
            for index in 0..vector.len() {
                applied[index] -= projection * old[index];
            }
        }
        let beta = applied
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        if beta <= 1e-12 || step + 1 == steps {
            break;
        }
        off_diagonal.push(beta);
        q_previous = q;
        q = applied.into_iter().map(|value| value / beta).collect();
        previous_beta = beta;
    }
    let dimension = alpha.len();
    let mut tridiagonal = DMatrix::<f64>::zeros(dimension, dimension);
    for index in 0..dimension {
        tridiagonal[(index, index)] = alpha[index];
        if index + 1 < dimension {
            tridiagonal[(index, index + 1)] = off_diagonal[index];
            tridiagonal[(index + 1, index)] = off_diagonal[index];
        }
    }
    let eigen = SymmetricEigen::new(tridiagonal);
    let transformed = DVector::from_iterator(
        dimension,
        (0..dimension).map(|eigen_index| {
            function(eigen.eigenvalues[eigen_index].max(eigenvalue_floor))
                * eigen.eigenvectors[(0, eigen_index)]
        }),
    );
    let coefficients = &eigen.eigenvectors * transformed;
    let mut output = vec![0.0; vector.len()];
    for basis_index in 0..dimension {
        for coordinate in 0..vector.len() {
            output[coordinate] += norm * basis[basis_index][coordinate] * coefficients[basis_index];
        }
    }
    ensure!(
        output.iter().all(|value| value.is_finite()),
        "Lanczos matrix function produced a non-finite result"
    );
    Ok(output)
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

    struct GaussianConditional;

    impl ConditionalLaplaceModel for GaussianConditional {
        fn hyper_dimension(&self) -> usize {
            2
        }

        fn latent_dimension(&self) -> usize {
            2
        }

        fn solve_latent_mode(
            &self,
            hyperparameters: &[f64],
            _warm_start: Option<&[f64]>,
        ) -> Result<ConditionalMode> {
            Ok(ConditionalMode {
                values: hyperparameters.to_vec(),
                active: vec![true, true],
                converged: true,
                iterations: 1,
            })
        }

        fn latent_hessian_vector_product(
            &self,
            _hyperparameters: &[f64],
            _mode: &[f64],
            vector: &[f64],
        ) -> Result<Vec<f64>> {
            Ok(vec![
                4.0 * vector[0] + vector[1],
                vector[0] + 2.0 * vector[1],
            ])
        }

        fn latent_hessian_diagonal(
            &self,
            _hyperparameters: &[f64],
            _mode: &[f64],
        ) -> Result<Vec<f64>> {
            Ok(vec![4.0, 2.0])
        }
    }

    #[test]
    fn lanczos_inverse_sqrt_is_exact_in_two_dimensions() {
        let matrix = [[4.0, 1.0], [1.0, 2.0]];
        let vector = [0.3, -1.2];
        let result = lanczos_matrix_function(
            &vector,
            2,
            1e-12,
            |input| {
                Ok(vec![
                    matrix[0][0] * input[0] + matrix[0][1] * input[1],
                    matrix[1][0] * input[0] + matrix[1][1] * input[1],
                ])
            },
            |value| value.sqrt().recip(),
        )
        .unwrap();
        let dense = DMatrix::from_row_slice(2, 2, &[4.0, 1.0, 1.0, 2.0]);
        let eigen = SymmetricEigen::new(dense);
        let inverse_sqrt = &eigen.eigenvectors
            * DMatrix::from_diagonal(&eigen.eigenvalues.map(|value: f64| value.sqrt().recip()))
            * eigen.eigenvectors.transpose();
        let expected = inverse_sqrt * DVector::from_column_slice(&vector);
        assert!((result[0] - expected[0]).abs() < 1e-10);
        assert!((result[1] - expected[1]).abs() < 1e-10);
    }

    #[test]
    fn dense_conditional_draw_uses_inverse_hessian_not_inverse_squared() {
        let covariance = LrvbCovariance {
            dimension: 2,
            values: vec![0.01, 0.0, 0.0, 0.01],
            diagnostics: crate::lrvb::LrvbDiagnostics {
                eta_dimension: 4,
                target_dimension: 2,
                probe_samples: 1,
                maximum_relative_asymmetry: 0.0,
                minimum_probe_curvature: 1.0,
                selected_solver: crate::math::KrylovMethod::Pcg,
                damping: 0.0,
                diagonal_minimum: 1.0,
                diagonal_maximum: 1.0,
            },
            solves: Vec::new(),
            minimum_eigenvalue_before_repair: 0.01,
            eigenvalues_repaired: 0,
        };
        let mut sampler = JointPosteriorSampler::new(
            &GaussianConditional,
            vec![0.0, 0.0],
            &covariance,
            PosteriorSamplerConfig {
                seed: 17,
                dense_latent_limit: 10,
                ..Default::default()
            },
        )
        .unwrap();
        let sample = sampler.draw_many(4_000).unwrap();
        let noises = sample
            .draws
            .iter()
            .map(|draw| {
                [
                    draw.latent_parameters[0] - draw.latent_mode[0],
                    draw.latent_parameters[1] - draw.latent_mode[1],
                ]
            })
            .collect::<Vec<_>>();
        let covariance00 =
            noises.iter().map(|noise| noise[0] * noise[0]).sum::<f64>() / noises.len() as f64;
        let covariance11 =
            noises.iter().map(|noise| noise[1] * noise[1]).sum::<f64>() / noises.len() as f64;
        // inverse([[4,1],[1,2]]) has diagonal (2/7, 4/7).
        assert!((covariance00 - 2.0 / 7.0).abs() < 0.025);
        assert!((covariance11 - 4.0 / 7.0).abs() < 0.04);
    }
}
