pub mod alo;
pub mod bilevel;
pub mod checkpoint;
pub mod data;
pub mod etwfe;
pub mod family;
pub mod glm;
pub mod inference;
pub mod math;
pub mod metrics;
pub mod model;
pub mod solver;

#[cfg(feature = "cubecl-wgpu")]
pub mod gpu;

pub use alo::{
    AloConfig, AloWarmStart, MetaReport, evaluate_alo_and_meta_gradients,
    evaluate_alo_and_meta_gradients_warm,
};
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
};
pub use family::{Family, FamilyKind, Link, LinkKind};
pub use glm::{
    ElasticNetPenalty, GlmData, GlmFistaConfig, GlmFit, GlmModel, MultinomialData, MultinomialFit,
    MultinomialModel, SparseDesign, solve_glm_fista, solve_multinomial_fista,
};
pub use inference::{
    ClusterVcov, VcovConfig, WaldResult, cluster_robust_vcov, delta_method, wald_test,
};
pub use math::{HessianMode, KrylovMethod};
pub use metrics::{DataDimensions, TimingSnapshot};
pub use model::{ForwardState, Model, ParameterLayout};
pub use solver::{FistaConfig, FistaReport, solve_fista};
