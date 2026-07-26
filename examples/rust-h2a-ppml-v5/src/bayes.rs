//! End-to-end ADVI → LRVB → conditional-Laplace posterior pipeline.

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use crate::advi::{AdviConfig, AdviReport, VariationalState, fit_advi};
use crate::family::FamilyKind;
use crate::glm::GlmData;
use crate::horseshoe::{
    HorseshoeLaplaceConfig, LaplaceTargetDiagnostics, RegularizedHorseshoeGlmTarget,
};
use crate::lrvb::{
    LrvbColumnBlock, LrvbConfig, LrvbCovariance, LrvbCovarianceEngine, LrvbWarmStart,
};
use crate::posterior::{JointPosteriorSampler, PosteriorSample, PosteriorSamplerConfig};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BayesianGlmRequest {
    pub family: FamilyKind,
    pub data: GlmData,
    #[serde(default)]
    pub horseshoe: HorseshoeLaplaceConfig,
    #[serde(default)]
    pub advi: AdviConfig,
    #[serde(default)]
    pub lrvb: LrvbConfig,
    #[serde(default)]
    pub sampler: PosteriorSamplerConfig,
    #[serde(default)]
    pub initial_mu: Option<Vec<f64>>,
    #[serde(default)]
    pub initial_log_std: Option<Vec<f64>>,
    /// If present, recover these full covariance columns instead of a dense matrix.
    #[serde(default)]
    pub covariance_columns: Option<Vec<usize>>,
    #[serde(default)]
    pub posterior_draws: usize,
    /// LRVB is an optimum-local theorem. Set only for diagnostics or deliberate approximations.
    #[serde(default)]
    pub allow_unconverged_advi: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BayesianGlmResult {
    pub hyper_dimension: usize,
    pub latent_dimension: usize,
    pub advi: AdviReport,
    pub laplace_at_variational_mean: LaplaceTargetDiagnostics,
    /// Present when a full covariance was requested and allowed by the dense guard.
    pub covariance: Option<LrvbCovariance>,
    /// Present for selected-column recovery.
    pub covariance_columns: Option<LrvbColumnBlock>,
    pub posterior: Option<PosteriorSample>,
}

pub fn fit_bayesian_glm(request: &BayesianGlmRequest) -> Result<BayesianGlmResult> {
    let target = RegularizedHorseshoeGlmTarget::new(
        request.family,
        request.data.clone(),
        request.horseshoe.clone(),
    )?;
    let hyper_dimension = target.hyper_dimension();
    let latent_dimension = target.latent_dimension();
    let default_mu = {
        let mut values = vec![0.0; hyper_dimension];
        values[0] = 0.1_f64.ln();
        values
    };
    let initial_mu = request.initial_mu.clone().unwrap_or(default_mu);
    let initial_log_std = request
        .initial_log_std
        .clone()
        .unwrap_or_else(|| vec![-2.0; hyper_dimension]);
    ensure!(
        initial_mu.len() == hyper_dimension && initial_log_std.len() == hyper_dimension,
        "Bayesian GLM initial variational shape mismatch"
    );
    let initial = VariationalState::with_coordinates(initial_mu, initial_log_std)?;
    let advi = fit_advi(&target, Some(initial), &request.advi)?;
    ensure!(
        advi.converged || request.allow_unconverged_advi,
        "ADVI did not satisfy its convergence criteria; LRVB requires a variational optimum (increase iterations/probes, relax tolerances, or explicitly set allow_unconverged_advi for diagnostics)"
    );
    let (_, _, laplace_at_variational_mean) =
        target.value_gradient_and_diagnostics(&advi.state.mu)?;
    let engine = LrvbCovarianceEngine::new(request.lrvb.clone())?;
    let mut warm = LrvbWarmStart::default();
    let (covariance, covariance_columns) = if let Some(columns) = &request.covariance_columns {
        (
            None,
            Some(engine.solve_u_columns(&target, &advi.state.eta(), columns, Some(&mut warm))?),
        )
    } else {
        (
            Some(engine.retrieve_corrected_covariance(
                &target,
                &advi.state.eta(),
                Some(&mut warm),
            )?),
            None,
        )
    };
    ensure!(
        request.posterior_draws == 0 || covariance.is_some(),
        "joint posterior draws require the full LRVB covariance; omit covariance_columns and keep K within the dense limit"
    );
    let posterior = if request.posterior_draws == 0 {
        None
    } else {
        let covariance = covariance.as_ref().expect("validated dense covariance");
        let mut sampler = JointPosteriorSampler::new(
            &target,
            advi.state.mu.clone(),
            covariance,
            request.sampler.clone(),
        )?;
        Some(sampler.draw_many(request.posterior_draws)?)
    };
    Ok(BayesianGlmResult {
        hyper_dimension,
        latent_dimension,
        advi,
        laplace_at_variational_mean,
        covariance,
        covariance_columns,
        posterior,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glm::SparseDesign;
    use crate::lrvb::LrvbSolverChoice;

    #[test]
    fn selected_column_pipeline_runs_end_to_end() {
        let data = GlmData {
            design: SparseDesign::from_dense(
                vec![1.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 2.0],
                4,
                2,
                vec!["intercept".into(), "x".into()],
                0.0,
            )
            .unwrap(),
            y: vec![0.1, 0.9, 2.0, 2.8],
            weights: None,
            frequency_weights: None,
            offsets: None,
            trials: None,
            cluster_ids: None,
        };
        let result = fit_bayesian_glm(&BayesianGlmRequest {
            family: FamilyKind::Gaussian,
            data,
            horseshoe: HorseshoeLaplaceConfig {
                exact_trace_limit: 16,
                ..Default::default()
            },
            advi: AdviConfig {
                max_iterations: 8,
                samples_per_step: 4,
                patience: 2,
                ..Default::default()
            },
            lrvb: LrvbConfig {
                probe_samples: 4,
                damping: 1.0,
                solver: LrvbSolverChoice::Minres,
                symmetry_tolerance: 5e-2,
                krylov_rtol: 1e-5,
                krylov_max_steps: 100,
                ..Default::default()
            },
            sampler: PosteriorSamplerConfig::default(),
            initial_mu: None,
            initial_log_std: None,
            covariance_columns: Some(vec![0, 1]),
            posterior_draws: 0,
            allow_unconverged_advi: true,
        })
        .unwrap();
        assert_eq!(result.hyper_dimension, 4);
        assert_eq!(result.latent_dimension, 2);
        assert!(result.covariance.is_none());
        assert_eq!(result.covariance_columns.unwrap().values.len(), 8);
    }
}
