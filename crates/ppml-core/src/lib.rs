#[cfg(feature = "wgpu")]
mod accelerator;

pub mod alo;
pub mod data;
pub mod gpu;
pub mod math;
pub mod model;
pub mod solver;

pub use alo::{AloConfig, MetaReport, evaluate_alo};
pub use data::{Dimensions, PreparedData};
pub use gpu::{DeviceInfo, available_devices, preflight_device};
pub use math::{HessianMode, hessian_vector_product, objective, smooth_value_and_gradient};
pub use model::{Precision, forward, predictions};
pub use solver::{CheckpointOptions, FistaConfig, FistaReport, Heredity, solve_fista};

pub fn forward_wgpu(
    data: &PreparedData,
    coefficients: &[f64],
    selector: Option<&str>,
) -> anyhow::Result<model::ForwardState> {
    #[cfg(feature = "wgpu")]
    {
        accelerator::GpuEngine::new(data, selector)?.forward(coefficients)
    }
    #[cfg(not(feature = "wgpu"))]
    {
        let _ = (data, coefficients, selector);
        anyhow::bail!("ppml-estimator was built without WGPU support")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn diagnostics_wgpu(
    data: &PreparedData,
    coefficients: &[f64],
    l1: &[f64],
    l2: &[f64],
    vector: &[f64],
    hessian: HessianMode,
    selector: Option<&str>,
) -> anyhow::Result<(f64, Vec<f64>, Vec<f64>)> {
    #[cfg(feature = "wgpu")]
    {
        let mut engine = accelerator::GpuEngine::new(data, selector)?;
        let objective = engine.objective(coefficients, l1, l2)?;
        let (_, gradient, _) = engine.smooth_value_and_gradient(coefficients, l2)?;
        let hvp = engine.hessian_vector_product(coefficients, l2, vector, hessian)?;
        Ok((objective, gradient, hvp))
    }
    #[cfg(not(feature = "wgpu"))]
    {
        let _ = (data, coefficients, l1, l2, vector, hessian, selector);
        anyhow::bail!("ppml-estimator was built without WGPU support")
    }
}
