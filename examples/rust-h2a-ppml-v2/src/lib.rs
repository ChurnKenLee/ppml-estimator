pub mod alo;
pub mod bilevel;
pub mod checkpoint;
pub mod data;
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
pub use math::{HessianMode, KrylovMethod};
pub use metrics::{DataDimensions, TimingSnapshot};
pub use model::{ForwardState, Model, ParameterLayout};
pub use solver::{FistaConfig, FistaReport, solve_fista};
