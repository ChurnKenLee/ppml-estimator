//! Fused CubeCL kernels for the factorized categorical-signature forward pass.
//!
//! The production CPU implementation remains the `f64` correctness oracle. These
//! kernels intentionally use `f32`, matching the original JAX/Burn notebook and
//! the broadly portable WGPU numeric surface.

use anyhow::{Result, ensure};
use cubecl::prelude::*;

use crate::data::PreparedData;
use crate::model::{ForwardState, Model};

#[cube(launch)]
fn compose_signatures_kernel(
    parameters: &Array<f32>,
    parameter_row_offsets: &Array<u32>,
    metadata: &Array<u32>,
    combined: &mut Array<f32>,
) {
    let position = ABSOLUTE_POS;
    if position < combined.len() {
        let columns = metadata[0] as usize;
        let terms = metadata[1] as usize;
        let signature = position / columns;
        let column = position % columns;
        let mut value = 0.0f32;
        for term in 0..terms {
            let base = parameter_row_offsets[signature * terms + term] as usize;
            value += parameters[base + column];
        }
        combined[position] = value;
    }
}

#[cube(launch)]
fn soil_patch_kernel(
    combined: &Array<f32>,
    soil_signatures: &Array<u32>,
    patch_design: &Array<f32>,
    metadata: &Array<u32>,
    soil_contribution: &mut Array<f32>,
) {
    let soil = ABSOLUTE_POS;
    if soil < soil_contribution.len() {
        let columns = metadata[0] as usize;
        let d_county = metadata[2] as usize;
        let d_patch = metadata[3] as usize;
        let signature = soil_signatures[soil] as usize;
        let coefficient_base = signature * columns + 1 + d_county;
        let patch_base = soil * d_patch;
        let mut value = 0.0f32;
        for column in 0..d_patch {
            value += combined[coefficient_base + column] * patch_design[patch_base + column];
        }
        soil_contribution[soil] = value;
    }
}

#[cube(launch)]
#[allow(clippy::useless_conversion)]
fn fused_group_forward_kernel(
    parameters: &Array<f32>,
    combined: &Array<f32>,
    soil_contribution: &Array<f32>,
    county_design: &Array<f32>,
    exposure: &Array<f32>,
    group_patch_offsets: &Array<u32>,
    group_patch_indices: &Array<u32>,
    patch_soil_ids: &Array<u32>,
    soil_signatures: &Array<u32>,
    metadata: &Array<u32>,
    eta: &mut Array<f32>,
    active: &mut Array<u32>,
    workers: &mut Array<f32>,
    mu: &mut Array<f32>,
) {
    let group = ABSOLUTE_POS;
    if group < mu.len() {
        let columns = metadata[0] as usize;
        let d_county = metadata[2] as usize;
        let mut total = 0.0f32;
        let start = group_patch_offsets[group] as usize;
        let end = group_patch_offsets[group + 1] as usize;
        for cursor in start..end {
            let patch = group_patch_indices[cursor] as usize;
            let soil = patch_soil_ids[patch] as usize;
            let signature = soil_signatures[soil] as usize;
            let coefficient_base = signature * columns;
            let county_base = group * d_county;
            let mut raw = parameters[0] + combined[coefficient_base] + soil_contribution[soil];
            for column in 0..d_county {
                raw +=
                    combined[coefficient_base + 1 + column] * county_design[county_base + column];
            }
            let is_active = raw < 15.0f32;
            let clipped = if is_active { raw } else { 15.0f32.into() };
            let worker = exposure[patch] * clipped.exp();
            eta[patch] = clipped;
            active[patch] = if is_active { 1u32 } else { 0u32 };
            workers[patch] = worker;
            total += worker;
        }
        mu[group] = total;
    }
}

fn cube_count(elements: usize, cube_dim: u32) -> CubeCount {
    CubeCount::Static((elements as u32).div_ceil(cube_dim), 1, 1)
}

fn as_u32(values: &[usize], label: &str) -> Result<Vec<u32>> {
    values
        .iter()
        .map(|&value| u32::try_from(value).map_err(|_| anyhow::anyhow!("{label} exceeds u32")))
        .collect()
}

/// Execute the fused signature forward pass on any enabled CubeCL runtime.
pub fn forward_cubecl<R: Runtime>(
    device: &R::Device,
    model: &Model,
    data: &PreparedData,
) -> Result<ForwardState> {
    data.validate()?;
    ensure!(
        model.layout == crate::model::ParameterLayout::new(data)?,
        "model layout does not match CubeCL input data"
    );
    ensure!(
        data.n_patches() <= u32::MAX as usize,
        "too many patches for CubeCL"
    );

    let client = R::client(device);
    let columns = model.layout.columns_per_row;
    let terms = data.signatures.terms_per_signature();
    let parameters = model
        .params
        .iter()
        .map(|&value| value as f32)
        .collect::<Vec<_>>();
    let mut parameter_row_offsets = Vec::with_capacity(data.n_signatures() * terms);
    for signature in 0..data.n_signatures() {
        for order_index in 0..data.orders.len() {
            let start = data.signatures.order_offsets[order_index];
            let end = data.signatures.order_offsets[order_index + 1];
            for term in start..end {
                let row = data.signatures.rows[signature * terms + term];
                parameter_row_offsets.push(model.layout.row_offset(order_index, row));
            }
        }
    }
    let parameter_row_offsets = as_u32(&parameter_row_offsets, "parameter offset")?;
    let metadata = [
        u32::try_from(columns)?,
        u32::try_from(terms)?,
        u32::try_from(data.d_county)?,
        u32::try_from(data.d_patch)?,
    ];
    let soil_signatures = as_u32(&data.soil_signature_ids, "signature ID")?;
    let patch_soil_ids = as_u32(&data.soil_cell_ids, "soil ID")?;
    let group_patch_offsets = as_u32(&data.group_patch_offsets, "group patch offset")?;
    let group_patch_indices = as_u32(&data.group_patch_indices, "group patch index")?;
    let x_patch = data
        .x_patch
        .iter()
        .map(|&value| value as f32)
        .collect::<Vec<_>>();
    let x_county = data
        .x_county
        .iter()
        .map(|&value| value as f32)
        .collect::<Vec<_>>();
    let exposure = data
        .patch_exposure
        .iter()
        .map(|&value| value as f32)
        .collect::<Vec<_>>();

    let parameters_handle = client.create(cubecl::bytes::Bytes::from_elems(parameters.clone()));
    let parameter_offsets_handle = client.create(cubecl::bytes::Bytes::from_elems(
        parameter_row_offsets.clone(),
    ));
    let metadata_handle = client.create(cubecl::bytes::Bytes::from_elems(metadata.to_vec()));
    let soil_signatures_handle =
        client.create(cubecl::bytes::Bytes::from_elems(soil_signatures.clone()));
    let patch_soil_handle = client.create(cubecl::bytes::Bytes::from_elems(patch_soil_ids.clone()));
    let group_offsets_handle = client.create(cubecl::bytes::Bytes::from_elems(
        group_patch_offsets.clone(),
    ));
    let group_indices_handle = client.create(cubecl::bytes::Bytes::from_elems(
        group_patch_indices.clone(),
    ));
    let x_patch_handle = client.create(cubecl::bytes::Bytes::from_elems(x_patch.clone()));
    let x_county_handle = client.create(cubecl::bytes::Bytes::from_elems(x_county.clone()));
    let exposure_handle = client.create(cubecl::bytes::Bytes::from_elems(exposure.clone()));

    let combined_len = data.n_signatures() * columns;
    let combined_handle = client.empty(combined_len * core::mem::size_of::<f32>());
    let soil_handle = client.empty(data.n_soil_cells() * core::mem::size_of::<f32>());
    let eta_handle = client.empty(data.n_patches() * core::mem::size_of::<f32>());
    let active_handle = client.empty(data.n_patches() * core::mem::size_of::<u32>());
    let workers_handle = client.empty(data.n_patches() * core::mem::size_of::<f32>());
    let mu_handle = client.empty(data.num_groups * core::mem::size_of::<f32>());
    let cube_dim = 256;

    unsafe {
        compose_signatures_kernel::launch::<R>(
            &client,
            cube_count(combined_len, cube_dim),
            CubeDim::new_1d(cube_dim),
            ArrayArg::from_raw_parts(parameters_handle.clone(), parameters.len()),
            ArrayArg::from_raw_parts(parameter_offsets_handle, parameter_row_offsets.len()),
            ArrayArg::from_raw_parts(metadata_handle.clone(), metadata.len()),
            ArrayArg::from_raw_parts(combined_handle.clone(), combined_len),
        );
        soil_patch_kernel::launch::<R>(
            &client,
            cube_count(data.n_soil_cells(), cube_dim),
            CubeDim::new_1d(cube_dim),
            ArrayArg::from_raw_parts(combined_handle.clone(), combined_len),
            ArrayArg::from_raw_parts(soil_signatures_handle.clone(), soil_signatures.len()),
            ArrayArg::from_raw_parts(x_patch_handle, x_patch.len()),
            ArrayArg::from_raw_parts(metadata_handle.clone(), metadata.len()),
            ArrayArg::from_raw_parts(soil_handle.clone(), data.n_soil_cells()),
        );
        fused_group_forward_kernel::launch::<R>(
            &client,
            cube_count(data.num_groups, cube_dim),
            CubeDim::new_1d(cube_dim),
            ArrayArg::from_raw_parts(parameters_handle, parameters.len()),
            ArrayArg::from_raw_parts(combined_handle, combined_len),
            ArrayArg::from_raw_parts(soil_handle, data.n_soil_cells()),
            ArrayArg::from_raw_parts(x_county_handle, x_county.len()),
            ArrayArg::from_raw_parts(exposure_handle, exposure.len()),
            ArrayArg::from_raw_parts(group_offsets_handle, group_patch_offsets.len()),
            ArrayArg::from_raw_parts(group_indices_handle, group_patch_indices.len()),
            ArrayArg::from_raw_parts(patch_soil_handle, patch_soil_ids.len()),
            ArrayArg::from_raw_parts(soil_signatures_handle, soil_signatures.len()),
            ArrayArg::from_raw_parts(metadata_handle, metadata.len()),
            ArrayArg::from_raw_parts(eta_handle.clone(), data.n_patches()),
            ArrayArg::from_raw_parts(active_handle.clone(), data.n_patches()),
            ArrayArg::from_raw_parts(workers_handle.clone(), data.n_patches()),
            ArrayArg::from_raw_parts(mu_handle.clone(), data.num_groups),
        );
    }

    let eta_bytes = client.read_one(eta_handle)?;
    let active_bytes = client.read_one(active_handle)?;
    let workers_bytes = client.read_one(workers_handle)?;
    let mu_bytes = client.read_one(mu_handle)?;
    Ok(ForwardState {
        eta: f32::from_bytes(&eta_bytes)
            .iter()
            .map(|&value| value as f64)
            .collect(),
        unclipped: u32::from_bytes(&active_bytes)
            .iter()
            .map(|&value| value != 0)
            .collect(),
        workers: f32::from_bytes(&workers_bytes)
            .iter()
            .map(|&value| value as f64)
            .collect(),
        mu: f32::from_bytes(&mu_bytes)
            .iter()
            .map(|&value| value as f64)
            .collect(),
    })
}

#[cfg(feature = "cubecl-wgpu")]
pub fn forward_cubecl_wgpu(
    device: &cubecl::wgpu::WgpuDevice,
    model: &Model,
    data: &PreparedData,
) -> Result<ForwardState> {
    forward_cubecl::<cubecl::wgpu::WgpuRuntime>(device, model, data)
}
