pub mod admm;
pub mod advi;
pub mod alo;
pub mod bayes;
pub mod bilevel;
pub mod checkpoint;
pub mod data;
pub mod etwfe;
pub mod family;
pub mod glm;
pub mod horseshoe;
pub mod inference;
pub mod lrvb;
pub mod math;
pub mod metrics;
pub mod model;
pub mod posterior;
pub mod solver;

#[cfg(feature = "cubecl-wgpu")]
pub mod gpu;

pub use admm::{AdmmConfig, AdmmReport, AdmmState, SolverMethod, solve_admm};
pub use advi::{
    AdviConfig, AdviEvaluation, AdviReport, DifferentiableLogDensity, GaussianLogDensity,
    VariationalState, evaluate_negative_elbo, fit_advi, normal_probes,
};
pub use alo::{
    AloConfig, AloWarmStart, MetaReport, evaluate_alo_and_meta_gradients,
    evaluate_alo_and_meta_gradients_warm,
};
pub use bayes::{BayesianGlmRequest, BayesianGlmResult, fit_bayesian_glm};
pub use bilevel::{
    BilevelConfig, BilevelResult, BilevelSession, BilevelStepReport, run_bilevel_optimization,
};
pub use data::{
    PreparedData, prepare_from_parquet, synthetic_data, synthetic_data_repeated,
    write_predictions_parquet,
};
pub use etwfe::{
    AttAggregation, AttEstimate, AttScale, CohortKey, EtwfeConfig, EtwfeDesign, EtwfeDimensions,
    EtwfePenaltyConfig, EtwfeRequest, EtwfeResult, EtwfeTimings, EventStudyConfig,
    ImputationResult, MundlakConfig, PanelInput, SamplingScheme, TreatmentMode, aggregate_atts,
    append_mundlak, build_etwfe_design, estimate_atts, fit_etwfe, fit_imputation,
    fit_imputation_with_solver,
};
pub use family::{Family, FamilyKind, Link, LinkKind};
pub use glm::{
    ElasticNetPenalty, GlmAdmmReport, GlmData, GlmFistaConfig, GlmFit, GlmModel, MultinomialData,
    MultinomialFit, MultinomialModel, SparseDesign, solve_glm, solve_glm_admm, solve_glm_fista,
    solve_multinomial_fista,
};
pub use horseshoe::{
    HorseshoeLaplaceConfig, LaplaceTargetDiagnostics, RegularizedHorseshoeGlmTarget, ScalePrior,
};
pub use inference::{
    ClusterVcov, VcovConfig, WaldResult, cluster_robust_vcov, delta_method, wald_test,
};
pub use lrvb::{
    LrvbColumnBlock, LrvbConfig, LrvbCovariance, LrvbCovarianceEngine, LrvbDiagnostics,
    LrvbSolveSummary, LrvbSolverChoice, LrvbWarmStart,
};
pub use math::{HessianMode, KrylovMethod};
pub use metrics::{DataDimensions, TimingSnapshot};
pub use model::{ForwardState, Model, ParameterLayout};
pub use posterior::{
    ConditionalLaplaceModel, ConditionalMode, JointPosteriorSampler, PosteriorDraw,
    PosteriorSample, PosteriorSamplerConfig, sample_joint_posterior,
};
pub use solver::{FistaConfig, FistaReport, solve_fista};
