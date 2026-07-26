pub mod alo;
pub mod bilevel;
pub mod checkpoint;
pub mod data;
pub mod math;
pub mod model;
pub mod solver;

pub use alo::{AloConfig, MetaReport, evaluate_alo_and_meta_gradients};
pub use bilevel::{BilevelConfig, BilevelResult, run_bilevel_optimization};
pub use data::{PreparedData, prepare_from_parquet, synthetic_data, write_predictions_parquet};
pub use model::{ForwardState, Model, ParameterLayout};
pub use solver::{FistaConfig, FistaReport, solve_fista};
