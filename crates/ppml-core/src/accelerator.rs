//! Portable WGPU f32 primitives for factorized PPML.
//!
//! Static CSR inputs and reusable work buffers are uploaded once per `GpuEngine`.
//! Every reduction has a single owning invocation, so results never depend on
//! floating-point atomics.

use std::sync::{Arc, Mutex, mpsc};

use anyhow::{Context, Result, bail, ensure};
use bytemuck::{Pod, Zeroable, cast_slice};
use wgpu::util::DeviceExt;

use crate::data::PreparedData;
use crate::gpu::request_device;
use crate::math::HessianMode;
use crate::model::{ForwardState, MU_EPSILON};

const WORKGROUP_SIZE: u32 = 128;

const SHADER: &str = r#"
struct Params {
    groups: u32,
    memberships: u32,
    features: u32,
    _pad0: u32,
    weight_sum: f32,
    predictor_clip: f32,
    epsilon: f32,
    hessian_mode: u32,
}

struct MembershipInput {
    group: u32,
    design_start: u32,
    design_end: u32,
    exposure: f32,
}

struct GroupInput {
    membership_start: u32,
    membership_end: u32,
    outcome: f32,
    weight: f32,
    offset: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

struct DesignEntry {
    feature: u32,
    value: f32,
}

struct ReverseSpan {
    start: u32,
    end: u32,
    _pad0: u32,
    _pad1: u32,
}

struct ReverseEntry {
    membership: u32,
    value: f32,
}

struct MembershipWork {
    eta: f32,
    prediction: f32,
    residual: f32,
    direction: f32,
    is_active: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct GroupWork {
    prediction: f32,
    direction: f32,
    _pad0: f32,
    _pad1: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> membership_inputs: array<MembershipInput>;
@group(0) @binding(2) var<storage, read> group_inputs: array<GroupInput>;
@group(0) @binding(3) var<storage, read> design_entries: array<DesignEntry>;
@group(0) @binding(4) var<storage, read> reverse_spans: array<ReverseSpan>;
@group(0) @binding(5) var<storage, read> reverse_entries: array<ReverseEntry>;
@group(0) @binding(6) var<storage, read> coefficients: array<f32>;
@group(0) @binding(7) var<storage, read> l1_rates: array<f32>;
@group(0) @binding(8) var<storage, read> l2_rates: array<f32>;
@group(0) @binding(9) var<storage, read_write> membership_work: array<MembershipWork>;
@group(0) @binding(10) var<storage, read_write> group_work: array<GroupWork>;
@group(0) @binding(11) var<storage, read_write> gradient: array<f32>;
@group(0) @binding(12) var<storage, read> vector: array<f32>;
@group(0) @binding(13) var<storage, read_write> output: array<f32>;
@group(0) @binding(14) var<storage, read_write> scalars: array<f32>;

@compute @workgroup_size(128)
fn forward_kernel(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let membership = invocation.x;
    if membership >= params.memberships {
        return;
    }
    let input = membership_inputs[membership];
    var raw = group_inputs[input.group].offset;
    var entry = input.design_start;
    loop {
        if entry >= input.design_end {
            break;
        }
        let design = design_entries[entry];
        raw += coefficients[design.feature] * design.value;
        entry += 1u;
    }
    let eta = min(raw, params.predictor_clip);
    membership_work[membership].eta = eta;
    membership_work[membership].prediction = input.exposure * exp(eta);
    membership_work[membership].residual = 0.0;
    membership_work[membership].direction = 0.0;
    membership_work[membership].is_active = select(0u, 1u, raw < params.predictor_clip);
}

@compute @workgroup_size(128)
fn group_reduce_kernel(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let group = invocation.x;
    if group >= params.groups {
        return;
    }
    let input = group_inputs[group];
    var total = 0.0;
    var membership = input.membership_start;
    loop {
        if membership >= input.membership_end {
            break;
        }
        total += membership_work[membership].prediction;
        membership += 1u;
    }
    group_work[group].prediction = total;
    group_work[group].direction = 0.0;
}

@compute @workgroup_size(128)
fn residual_kernel(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let membership = invocation.x;
    if membership >= params.memberships {
        return;
    }
    if membership_work[membership].is_active == 0u {
        membership_work[membership].residual = 0.0;
        return;
    }
    let group = membership_inputs[membership].group;
    let group_input = group_inputs[group];
    let mu = group_work[group].prediction;
    membership_work[membership].residual =
        group_input.weight / params.weight_sum
        * (1.0 - group_input.outcome / (mu + params.epsilon))
        * membership_work[membership].prediction;
}

@compute @workgroup_size(128)
fn gradient_kernel(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let feature = invocation.x;
    if feature >= params.features {
        return;
    }
    let span = reverse_spans[feature];
    var total = 0.0;
    var entry = span.start;
    loop {
        if entry >= span.end {
            break;
        }
        let reverse = reverse_entries[entry];
        total += membership_work[reverse.membership].residual * reverse.value;
        entry += 1u;
    }
    gradient[feature] = total + 2.0 * l2_rates[feature] * coefficients[feature];
}

@compute @workgroup_size(1)
fn objective_kernel(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if invocation.x != 0u {
        return;
    }
    var likelihood = 0.0;
    var group = 0u;
    loop {
        if group >= params.groups {
            break;
        }
        let input = group_inputs[group];
        let mu = group_work[group].prediction;
        likelihood += input.weight * (mu - input.outcome * log(mu + params.epsilon));
        group += 1u;
    }
    likelihood /= params.weight_sum;
    var ridge = 0.0;
    var lasso = 0.0;
    var feature = 0u;
    loop {
        if feature >= params.features {
            break;
        }
        let coefficient = coefficients[feature];
        ridge += l2_rates[feature] * coefficient * coefficient;
        lasso += l1_rates[feature] * abs(coefficient);
        feature += 1u;
    }
    scalars[0] = likelihood + ridge;
    scalars[1] = likelihood + ridge + lasso;
}

@compute @workgroup_size(128)
fn direction_kernel(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let membership = invocation.x;
    if membership >= params.memberships {
        return;
    }
    if membership_work[membership].is_active == 0u {
        membership_work[membership].direction = 0.0;
        return;
    }
    let input = membership_inputs[membership];
    var total = 0.0;
    var entry = input.design_start;
    loop {
        if entry >= input.design_end {
            break;
        }
        let design = design_entries[entry];
        total += vector[design.feature] * design.value;
        entry += 1u;
    }
    membership_work[membership].direction = total;
}

@compute @workgroup_size(128)
fn group_direction_kernel(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let group = invocation.x;
    if group >= params.groups {
        return;
    }
    let input = group_inputs[group];
    var total = 0.0;
    var membership = input.membership_start;
    loop {
        if membership >= input.membership_end {
            break;
        }
        total += membership_work[membership].prediction
            * membership_work[membership].direction;
        membership += 1u;
    }
    group_work[group].direction = total;
}

@compute @workgroup_size(128)
fn hvp_residual_kernel(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let membership = invocation.x;
    if membership >= params.memberships {
        return;
    }
    if membership_work[membership].is_active == 0u {
        membership_work[membership].residual = 0.0;
        return;
    }
    let group = membership_inputs[membership].group;
    let input = group_inputs[group];
    let mu = group_work[group].prediction;
    let denominator = mu + params.epsilon;
    var coefficient = membership_work[membership].prediction
        * group_work[group].direction / denominator;
    if params.hessian_mode == 1u {
        let first = 1.0 - input.outcome / denominator;
        let outer_direction = input.outcome * group_work[group].direction
            / (denominator * denominator);
        coefficient = membership_work[membership].prediction
            * (first * membership_work[membership].direction + outer_direction);
    }
    membership_work[membership].residual =
        input.weight / params.weight_sum * coefficient;
}

@compute @workgroup_size(128)
fn hvp_scatter_kernel(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let feature = invocation.x;
    if feature >= params.features {
        return;
    }
    let span = reverse_spans[feature];
    var total = 0.0;
    var entry = span.start;
    loop {
        if entry >= span.end {
            break;
        }
        let reverse = reverse_entries[entry];
        total += membership_work[reverse.membership].residual * reverse.value;
        entry += 1u;
    }
    output[feature] = total + 2.0 * l2_rates[feature] * vector[feature];
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    groups: u32,
    memberships: u32,
    features: u32,
    _pad0: u32,
    weight_sum: f32,
    predictor_clip: f32,
    epsilon: f32,
    hessian_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MembershipInput {
    group: u32,
    design_start: u32,
    design_end: u32,
    exposure: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GroupInput {
    membership_start: u32,
    membership_end: u32,
    outcome: f32,
    weight: f32,
    offset: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DesignEntry {
    feature: u32,
    value: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ReverseSpan {
    start: u32,
    end: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ReverseEntry {
    membership: u32,
    value: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MembershipWork {
    eta: f32,
    prediction: f32,
    residual: f32,
    direction: f32,
    active: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GroupWork {
    prediction: f32,
    direction: f32,
    _pad0: f32,
    _pad1: f32,
}

struct Pipelines {
    forward: wgpu::ComputePipeline,
    group_reduce: wgpu::ComputePipeline,
    residual: wgpu::ComputePipeline,
    gradient: wgpu::ComputePipeline,
    objective: wgpu::ComputePipeline,
    direction: wgpu::ComputePipeline,
    group_direction: wgpu::ComputePipeline,
    hvp_residual: wgpu::ComputePipeline,
    hvp_scatter: wgpu::ComputePipeline,
}

struct Buffers {
    params: wgpu::Buffer,
    membership_inputs: wgpu::Buffer,
    group_inputs: wgpu::Buffer,
    design_entries: wgpu::Buffer,
    reverse_spans: wgpu::Buffer,
    reverse_entries: wgpu::Buffer,
    coefficients: wgpu::Buffer,
    l1: wgpu::Buffer,
    l2: wgpu::Buffer,
    membership_work: wgpu::Buffer,
    group_work: wgpu::Buffer,
    gradient: wgpu::Buffer,
    vector: wgpu::Buffer,
    output: wgpu::Buffer,
    scalars: wgpu::Buffer,
}

pub(crate) struct GpuEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: Pipelines,
    buffers: Buffers,
    groups: usize,
    memberships: usize,
    features: usize,
    params: Params,
    lost: Arc<Mutex<Option<String>>>,
}

fn checked_u32(value: usize, label: &str) -> Result<u32> {
    u32::try_from(value).with_context(|| format!("{label} exceeds the WGPU u32 index limit"))
}

fn checked_f32(value: f64, label: &str) -> Result<f32> {
    let converted = value as f32;
    ensure!(
        converted.is_finite(),
        "{label} cannot be represented by the WGPU f32 backend"
    );
    Ok(converted)
}

fn padded<T: Pod + Zeroable>(values: Vec<T>) -> Vec<T> {
    if values.is_empty() {
        vec![T::zeroed()]
    } else {
        values
    }
}

fn storage_buffer<T: Pod>(
    device: &wgpu::Device,
    label: &str,
    values: &[T],
    extra_usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: cast_slice(values),
        usage: wgpu::BufferUsages::STORAGE | extra_usage,
    })
}

fn pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry_point),
        layout: None,
        module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

impl GpuEngine {
    pub(crate) fn new(data: &PreparedData, selector: Option<&str>) -> Result<Self> {
        data.validate()?;
        let requested = request_device(selector, false)?;
        let device = requested.device;
        let queue = requested.queue;
        let lost = Arc::new(Mutex::new(None));
        let lost_callback = Arc::clone(&lost);
        device.set_device_lost_callback(move |reason, message| {
            if let Ok(mut state) = lost_callback.lock() {
                *state = Some(format!("{reason:?}: {message}"));
            }
        });

        let groups = data.num_groups;
        let memberships = data.memberships();
        let features = data.features();
        let params = Params {
            groups: checked_u32(groups, "group count")?,
            memberships: checked_u32(memberships, "membership count")?,
            features: checked_u32(features, "feature count")?,
            _pad0: 0,
            weight_sum: checked_f32(data.weight_sum(), "weight sum")?,
            predictor_clip: checked_f32(data.predictor_clip, "predictor clip")?,
            epsilon: MU_EPSILON as f32,
            hessian_mode: 0,
        };
        let membership_inputs = (0..memberships)
            .map(|membership| {
                Ok(MembershipInput {
                    group: checked_u32(data.membership_groups[membership], "group index")?,
                    design_start: checked_u32(data.row_offsets[membership], "design-entry offset")?,
                    design_end: checked_u32(
                        data.row_offsets[membership + 1],
                        "design-entry offset",
                    )?,
                    exposure: checked_f32(data.exposure[membership], "exposure")?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let group_inputs = (0..groups)
            .map(|group| {
                Ok(GroupInput {
                    membership_start: checked_u32(data.group_offsets[group], "membership offset")?,
                    membership_end: checked_u32(
                        data.group_offsets[group + 1],
                        "membership offset",
                    )?,
                    outcome: checked_f32(data.outcomes[group], "outcome")?,
                    weight: checked_f32(data.weights[group], "weight")?,
                    offset: checked_f32(data.offsets[group], "offset")?,
                    _pad0: 0.0,
                    _pad1: 0.0,
                    _pad2: 0.0,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let design_entries = padded(
            data.feature_indices
                .iter()
                .zip(&data.feature_values)
                .map(|(&feature, &value)| {
                    Ok(DesignEntry {
                        feature: checked_u32(feature, "feature index")?,
                        value: checked_f32(value, "design value")?,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
        );
        let reverse_spans = (0..features)
            .map(|feature| {
                Ok(ReverseSpan {
                    start: checked_u32(data.reverse_offsets[feature], "reverse-entry offset")?,
                    end: checked_u32(data.reverse_offsets[feature + 1], "reverse-entry offset")?,
                    _pad0: 0,
                    _pad1: 0,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let reverse_entries = padded(
            data.reverse_memberships
                .iter()
                .zip(&data.reverse_values)
                .map(|(&membership, &value)| {
                    Ok(ReverseEntry {
                        membership: checked_u32(membership, "membership index")?,
                        value: checked_f32(value, "reverse design value")?,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
        );

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ppml-estimator kernels"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipelines = Pipelines {
            forward: pipeline(&device, &module, "forward_kernel"),
            group_reduce: pipeline(&device, &module, "group_reduce_kernel"),
            residual: pipeline(&device, &module, "residual_kernel"),
            gradient: pipeline(&device, &module, "gradient_kernel"),
            objective: pipeline(&device, &module, "objective_kernel"),
            direction: pipeline(&device, &module, "direction_kernel"),
            group_direction: pipeline(&device, &module, "group_direction_kernel"),
            hvp_residual: pipeline(&device, &module, "hvp_residual_kernel"),
            hvp_scatter: pipeline(&device, &module, "hvp_scatter_kernel"),
        };

        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ppml params"),
            contents: cast_slice(&[params]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let zero_features = vec![0.0f32; features];
        let buffers = Buffers {
            params: params_buffer,
            membership_inputs: storage_buffer(
                &device,
                "membership inputs",
                &membership_inputs,
                wgpu::BufferUsages::empty(),
            ),
            group_inputs: storage_buffer(
                &device,
                "group inputs",
                &group_inputs,
                wgpu::BufferUsages::empty(),
            ),
            design_entries: storage_buffer(
                &device,
                "design entries",
                &design_entries,
                wgpu::BufferUsages::empty(),
            ),
            reverse_spans: storage_buffer(
                &device,
                "reverse spans",
                &reverse_spans,
                wgpu::BufferUsages::empty(),
            ),
            reverse_entries: storage_buffer(
                &device,
                "reverse entries",
                &reverse_entries,
                wgpu::BufferUsages::empty(),
            ),
            coefficients: storage_buffer(
                &device,
                "coefficients",
                &zero_features,
                wgpu::BufferUsages::COPY_DST,
            ),
            l1: storage_buffer(
                &device,
                "l1 rates",
                &zero_features,
                wgpu::BufferUsages::COPY_DST,
            ),
            l2: storage_buffer(
                &device,
                "l2 rates",
                &zero_features,
                wgpu::BufferUsages::COPY_DST,
            ),
            membership_work: storage_buffer(
                &device,
                "membership work",
                &vec![MembershipWork::zeroed(); memberships],
                wgpu::BufferUsages::COPY_SRC,
            ),
            group_work: storage_buffer(
                &device,
                "group work",
                &vec![GroupWork::zeroed(); groups],
                wgpu::BufferUsages::COPY_SRC,
            ),
            gradient: storage_buffer(
                &device,
                "gradient",
                &zero_features,
                wgpu::BufferUsages::COPY_SRC,
            ),
            vector: storage_buffer(
                &device,
                "vector",
                &zero_features,
                wgpu::BufferUsages::COPY_DST,
            ),
            output: storage_buffer(
                &device,
                "operator output",
                &zero_features,
                wgpu::BufferUsages::COPY_SRC,
            ),
            scalars: storage_buffer(
                &device,
                "objective scalars",
                &[0.0f32; 2],
                wgpu::BufferUsages::COPY_SRC,
            ),
        };
        Ok(Self {
            device,
            queue,
            pipelines,
            buffers,
            groups,
            memberships,
            features,
            params,
            lost,
        })
    }

    fn ensure_healthy(&self) -> Result<()> {
        let state = self
            .lost
            .lock()
            .map_err(|_| anyhow::anyhow!("WGPU device-loss state is poisoned"))?;
        if let Some(message) = state.as_deref() {
            bail!("WGPU device was lost: {message}");
        }
        Ok(())
    }

    fn upload_f32(&self, buffer: &wgpu::Buffer, values: &[f64], label: &str) -> Result<()> {
        ensure!(values.len() == self.features, "{label} length mismatch");
        let converted = values
            .iter()
            .map(|&value| checked_f32(value, label))
            .collect::<Result<Vec<_>>>()?;
        self.queue.write_buffer(buffer, 0, cast_slice(&converted));
        Ok(())
    }

    fn bind_group(
        &self,
        pipeline: &wgpu::ComputePipeline,
        entries: &[(u32, &wgpu::Buffer)],
    ) -> wgpu::BindGroup {
        let layout = pipeline.get_bind_group_layout(0);
        let entries = entries
            .iter()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: *binding,
                resource: buffer.as_entire_binding(),
            })
            .collect::<Vec<_>>();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &entries,
        })
    }

    fn encode_dispatch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        entries: &[(u32, &wgpu::Buffer)],
        elements: usize,
    ) {
        let bind_group = self.bind_group(pipeline, entries);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(
            checked_u32(elements, "dispatch size")
                .expect("validated data dimensions")
                .div_ceil(WORKGROUP_SIZE),
            1,
            1,
        );
    }

    fn encode_forward(&self, encoder: &mut wgpu::CommandEncoder) {
        self.encode_dispatch(
            encoder,
            &self.pipelines.forward,
            &[
                (0, &self.buffers.params),
                (1, &self.buffers.membership_inputs),
                (2, &self.buffers.group_inputs),
                (3, &self.buffers.design_entries),
                (6, &self.buffers.coefficients),
                (9, &self.buffers.membership_work),
            ],
            self.memberships,
        );
        self.encode_dispatch(
            encoder,
            &self.pipelines.group_reduce,
            &[
                (0, &self.buffers.params),
                (2, &self.buffers.group_inputs),
                (9, &self.buffers.membership_work),
                (10, &self.buffers.group_work),
            ],
            self.groups,
        );
    }

    fn encode_objective(&self, encoder: &mut wgpu::CommandEncoder) {
        self.encode_dispatch(
            encoder,
            &self.pipelines.objective,
            &[
                (0, &self.buffers.params),
                (2, &self.buffers.group_inputs),
                (6, &self.buffers.coefficients),
                (7, &self.buffers.l1),
                (8, &self.buffers.l2),
                (10, &self.buffers.group_work),
                (14, &self.buffers.scalars),
            ],
            1,
        );
    }

    fn encode_gradient(&self, encoder: &mut wgpu::CommandEncoder) {
        self.encode_dispatch(
            encoder,
            &self.pipelines.residual,
            &[
                (0, &self.buffers.params),
                (1, &self.buffers.membership_inputs),
                (2, &self.buffers.group_inputs),
                (9, &self.buffers.membership_work),
                (10, &self.buffers.group_work),
            ],
            self.memberships,
        );
        self.encode_dispatch(
            encoder,
            &self.pipelines.gradient,
            &[
                (0, &self.buffers.params),
                (4, &self.buffers.reverse_spans),
                (5, &self.buffers.reverse_entries),
                (6, &self.buffers.coefficients),
                (8, &self.buffers.l2),
                (9, &self.buffers.membership_work),
                (11, &self.buffers.gradient),
            ],
            self.features,
        );
    }

    fn submit(&self, encoder: wgpu::CommandEncoder) -> Result<()> {
        self.ensure_healthy()?;
        self.queue.submit(Some(encoder.finish()));
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("waiting for WGPU work")?;
        self.ensure_healthy()
    }

    fn download<T: Pod>(&self, source: &wgpu::Buffer, length: usize) -> Result<Vec<T>> {
        let size = (std::mem::size_of::<T>() * length) as wgpu::BufferAddress;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ppml readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ppml readback"),
            });
        encoder.copy_buffer_to_buffer(source, 0, &staging, 0, size);
        let submission = self.queue.submit(Some(encoder.finish()));
        let slice = staging.slice(..);
        let (sender, receiver) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .context("waiting for WGPU readback")?;
        receiver
            .recv()
            .context("receiving WGPU mapping result")?
            .context("mapping WGPU readback buffer")?;
        let mapped = slice.get_mapped_range();
        let values = cast_slice::<u8, T>(&mapped).to_vec();
        drop(mapped);
        staging.unmap();
        self.ensure_healthy()?;
        Ok(values)
    }

    fn upload_problem(&self, coefficients: &[f64], l1: &[f64], l2: &[f64]) -> Result<()> {
        self.upload_f32(&self.buffers.coefficients, coefficients, "coefficient")?;
        self.upload_f32(&self.buffers.l1, l1, "L1 rate")?;
        self.upload_f32(&self.buffers.l2, l2, "L2 rate")?;
        Ok(())
    }

    pub(crate) fn objective(&self, coefficients: &[f64], l1: &[f64], l2: &[f64]) -> Result<f64> {
        self.upload_problem(coefficients, l1, l2)?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ppml objective"),
            });
        self.encode_forward(&mut encoder);
        self.encode_objective(&mut encoder);
        self.submit(encoder)?;
        let scalars = self.download::<f32>(&self.buffers.scalars, 2)?;
        let value = scalars[1] as f64;
        ensure!(value.is_finite(), "WGPU objective is not finite");
        Ok(value)
    }

    pub(crate) fn smooth_value_and_gradient(
        &self,
        coefficients: &[f64],
        l2: &[f64],
    ) -> Result<(f64, Vec<f64>, ForwardState)> {
        let zeros = vec![0.0; self.features];
        self.upload_problem(coefficients, &zeros, l2)?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ppml value and gradient"),
            });
        self.encode_forward(&mut encoder);
        self.encode_gradient(&mut encoder);
        self.encode_objective(&mut encoder);
        self.submit(encoder)?;
        let scalars = self.download::<f32>(&self.buffers.scalars, 2)?;
        let gradient = self
            .download::<f32>(&self.buffers.gradient, self.features)?
            .into_iter()
            .map(f64::from)
            .collect::<Vec<_>>();
        let state = self.read_forward_state()?;
        ensure!(
            scalars[0].is_finite() && gradient.iter().all(|value| value.is_finite()),
            "WGPU value or gradient is not finite"
        );
        Ok((scalars[0] as f64, gradient, state))
    }

    pub(crate) fn forward(&self, coefficients: &[f64]) -> Result<ForwardState> {
        self.upload_f32(&self.buffers.coefficients, coefficients, "coefficient")?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ppml forward"),
            });
        self.encode_forward(&mut encoder);
        self.submit(encoder)?;
        self.read_forward_state()
    }

    fn read_forward_state(&self) -> Result<ForwardState> {
        let memberships =
            self.download::<MembershipWork>(&self.buffers.membership_work, self.memberships)?;
        let groups = self.download::<GroupWork>(&self.buffers.group_work, self.groups)?;
        let state = ForwardState {
            eta: memberships.iter().map(|value| value.eta as f64).collect(),
            unclipped: memberships.iter().map(|value| value.active != 0).collect(),
            memberships: memberships
                .iter()
                .map(|value| value.prediction as f64)
                .collect(),
            groups: groups.iter().map(|value| value.prediction as f64).collect(),
        };
        ensure!(
            state
                .groups
                .iter()
                .chain(&state.memberships)
                .all(|value| value.is_finite() && *value >= 0.0),
            "WGPU prediction produced NaN or infinity"
        );
        Ok(state)
    }

    pub(crate) fn hessian_vector_product(
        &mut self,
        coefficients: &[f64],
        l2: &[f64],
        vector: &[f64],
        mode: HessianMode,
    ) -> Result<Vec<f64>> {
        let zeros = vec![0.0; self.features];
        self.upload_problem(coefficients, &zeros, l2)?;
        self.upload_f32(&self.buffers.vector, vector, "Hessian vector")?;
        self.params.hessian_mode = match mode {
            HessianMode::Fisher => 0,
            HessianMode::Observed => 1,
        };
        self.queue
            .write_buffer(&self.buffers.params, 0, cast_slice(&[self.params]));
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ppml Hessian-vector product"),
            });
        self.encode_forward(&mut encoder);
        self.encode_dispatch(
            &mut encoder,
            &self.pipelines.direction,
            &[
                (0, &self.buffers.params),
                (1, &self.buffers.membership_inputs),
                (3, &self.buffers.design_entries),
                (9, &self.buffers.membership_work),
                (12, &self.buffers.vector),
            ],
            self.memberships,
        );
        self.encode_dispatch(
            &mut encoder,
            &self.pipelines.group_direction,
            &[
                (0, &self.buffers.params),
                (2, &self.buffers.group_inputs),
                (9, &self.buffers.membership_work),
                (10, &self.buffers.group_work),
            ],
            self.groups,
        );
        self.encode_dispatch(
            &mut encoder,
            &self.pipelines.hvp_residual,
            &[
                (0, &self.buffers.params),
                (1, &self.buffers.membership_inputs),
                (2, &self.buffers.group_inputs),
                (9, &self.buffers.membership_work),
                (10, &self.buffers.group_work),
            ],
            self.memberships,
        );
        self.encode_dispatch(
            &mut encoder,
            &self.pipelines.hvp_scatter,
            &[
                (0, &self.buffers.params),
                (4, &self.buffers.reverse_spans),
                (5, &self.buffers.reverse_entries),
                (8, &self.buffers.l2),
                (9, &self.buffers.membership_work),
                (12, &self.buffers.vector),
                (13, &self.buffers.output),
            ],
            self.features,
        );
        self.submit(encoder)?;
        self.params.hessian_mode = 0;
        let result = self
            .download::<f32>(&self.buffers.output, self.features)?
            .into_iter()
            .map(f64::from)
            .collect::<Vec<_>>();
        ensure!(
            result.iter().all(|value| value.is_finite()),
            "WGPU Hessian-vector product is not finite"
        );
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::tiny_data;
    use crate::math::{hessian_vector_product, objective, smooth_value_and_gradient};
    use crate::model::Precision;

    #[test]
    fn wgpu_kernels_track_the_f32_oracle_when_an_adapter_exists() {
        let data = tiny_data();
        let Ok(mut engine) = GpuEngine::new(&data, None) else {
            return;
        };
        let coefficients = [0.2, -0.1];
        let l1 = [0.0, 0.02];
        let l2 = [0.0, 0.01];
        let vector = [0.4, 0.7];

        let gpu_objective = engine
            .objective(&coefficients, &l1, &l2)
            .expect("WGPU objective");
        let cpu_objective =
            objective(&data, &coefficients, &l1, &l2, Precision::F32).expect("CPU objective");
        assert!((gpu_objective - cpu_objective).abs() < 2e-4);

        let (_, gpu_gradient, gpu_state) = engine
            .smooth_value_and_gradient(&coefficients, &l2)
            .expect("WGPU gradient");
        let (_, cpu_gradient, cpu_state) =
            smooth_value_and_gradient(&data, &coefficients, &l2, Precision::F32)
                .expect("CPU gradient");
        for (gpu, cpu) in gpu_gradient.iter().zip(cpu_gradient) {
            assert!((gpu - cpu).abs() < 5e-4);
        }
        for (gpu, cpu) in gpu_state.groups.iter().zip(&cpu_state.groups) {
            assert!((gpu - cpu).abs() < 2e-4);
        }

        let gpu_hvp = engine
            .hessian_vector_product(&coefficients, &l2, &vector, HessianMode::Fisher)
            .expect("WGPU HVP");
        let cpu_hvp = hessian_vector_product(
            &data,
            &cpu_state,
            &l2,
            &vector,
            Precision::F32,
            HessianMode::Fisher,
        );
        for (gpu, cpu) in gpu_hvp.iter().zip(cpu_hvp) {
            assert!((gpu - cpu).abs() < 5e-4);
        }
    }
}
