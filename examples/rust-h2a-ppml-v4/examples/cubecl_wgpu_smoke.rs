#[cfg(feature = "cubecl-wgpu")]
fn main() -> anyhow::Result<()> {
    use h2a_ppml::gpu::forward_cubecl_wgpu;
    use h2a_ppml::{Model, ParameterLayout, synthetic_data};

    let data = synthetic_data();
    let model = Model::random(ParameterLayout::new(&data)?, 123);
    let reference = model.forward(&data)?;
    let device = cubecl::wgpu::WgpuDevice::default();
    let fused = forward_cubecl_wgpu(&device, &model, &data)?;

    for (expected, actual) in reference.eta.iter().zip(&fused.eta) {
        anyhow::ensure!((expected - actual).abs() < 2e-5, "eta mismatch");
    }
    for (expected, actual) in reference.workers.iter().zip(&fused.workers) {
        anyhow::ensure!((expected - actual).abs() < 2e-3, "worker mismatch");
    }
    for (expected, actual) in reference.mu.iter().zip(&fused.mu) {
        anyhow::ensure!((expected - actual).abs() < 2e-3, "group total mismatch");
    }
    println!("CubeCL/WGPU fused forward matches the Rayon oracle");
    Ok(())
}

#[cfg(not(feature = "cubecl-wgpu"))]
fn main() {
    eprintln!("rerun with --features cubecl-wgpu");
}
