use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeviceInfo {
    pub index: usize,
    pub name: String,
    pub device_type: String,
    pub backend: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver: String,
    pub driver_info: String,
    pub is_hardware: bool,
}

#[cfg(feature = "wgpu")]
fn rank(device_type: wgpu::DeviceType) -> u8 {
    match device_type {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Cpu => 3,
        wgpu::DeviceType::Other => 4,
    }
}

#[cfg(feature = "wgpu")]
fn device_type_name(device_type: wgpu::DeviceType) -> &'static str {
    match device_type {
        wgpu::DeviceType::DiscreteGpu => "discrete",
        wgpu::DeviceType::IntegratedGpu => "integrated",
        wgpu::DeviceType::VirtualGpu => "virtual",
        wgpu::DeviceType::Cpu => "cpu",
        wgpu::DeviceType::Other => "other",
    }
}

#[cfg(feature = "wgpu")]
fn enumerate() -> Vec<(wgpu::Adapter, wgpu::AdapterInfo)> {
    let descriptor = wgpu::InstanceDescriptor::new_without_display_handle().with_env();
    let instance = wgpu::Instance::new(descriptor);
    let mut adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()))
        .into_iter()
        .map(|adapter| {
            let info = adapter.get_info();
            (adapter, info)
        })
        .collect::<Vec<_>>();
    adapters.sort_by(|left, right| {
        rank(left.1.device_type)
            .cmp(&rank(right.1.device_type))
            .then_with(|| left.1.name.cmp(&right.1.name))
            .then_with(|| format!("{:?}", left.1.backend).cmp(&format!("{:?}", right.1.backend)))
    });
    adapters
}

#[cfg(feature = "wgpu")]
fn public_info(index: usize, info: &wgpu::AdapterInfo) -> DeviceInfo {
    DeviceInfo {
        index,
        name: info.name.clone(),
        device_type: device_type_name(info.device_type).to_owned(),
        backend: format!("{:?}", info.backend).to_lowercase(),
        vendor_id: info.vendor,
        device_id: info.device,
        driver: info.driver.clone(),
        driver_info: info.driver_info.clone(),
        is_hardware: matches!(
            info.device_type,
            wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
        ),
    }
}

#[cfg(feature = "wgpu")]
pub fn available_devices() -> Vec<DeviceInfo> {
    enumerate()
        .iter()
        .enumerate()
        .map(|(index, (_, info))| public_info(index, info))
        .collect()
}

#[cfg(feature = "wgpu")]
pub(crate) struct RequestedDevice {
    pub info: DeviceInfo,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

#[cfg(feature = "wgpu")]
pub(crate) fn request_device(
    selector: Option<&str>,
    hardware_only: bool,
) -> Result<RequestedDevice> {
    let adapters = enumerate();
    let candidates = adapters
        .into_iter()
        .enumerate()
        .filter(|(_, (_, info))| {
            !hardware_only
                || matches!(
                    info.device_type,
                    wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
                )
        })
        .collect::<Vec<_>>();
    if candidates.is_empty() {
        if hardware_only {
            bail!("no discrete or integrated WGPU adapter is available");
        }
        bail!("no WGPU adapter is available");
    }
    let selected = if let Some(selector) = selector {
        if let Ok(index) = selector.parse::<usize>() {
            candidates
                .into_iter()
                .find(|(candidate, _)| *candidate == index)
                .ok_or_else(|| anyhow::anyhow!("WGPU adapter index {index} is not available"))?
        } else {
            let normalized = selector.to_lowercase();
            let mut matches = candidates
                .into_iter()
                .filter(|(_, (_, info))| info.name.to_lowercase().contains(&normalized))
                .collect::<Vec<_>>();
            if matches.len() != 1 {
                bail!(
                    "device selector {selector:?} matched {} WGPU adapters; use an exact index",
                    matches.len()
                );
            }
            matches.remove(0)
        }
    } else {
        candidates
            .into_iter()
            .next()
            .expect("candidates is non-empty")
    };
    let (index, (adapter, info)) = selected;
    let (device, queue) = pollster::block_on(
        adapter.request_device(&wgpu::DeviceDescriptor::default()),
    )
    .map_err(|error| anyhow::anyhow!("initializing WGPU adapter {:?}: {error}", info.name))?;
    Ok(RequestedDevice {
        info: public_info(index, &info),
        device,
        queue,
    })
}

#[cfg(not(feature = "wgpu"))]
pub fn available_devices() -> Vec<DeviceInfo> {
    Vec::new()
}

#[cfg(feature = "wgpu")]
pub fn preflight_device(selector: Option<&str>, hardware_only: bool) -> Result<DeviceInfo> {
    Ok(request_device(selector, hardware_only)?.info)
}

#[cfg(not(feature = "wgpu"))]
pub fn preflight_device(_selector: Option<&str>, _hardware_only: bool) -> Result<DeviceInfo> {
    bail!("ppml-estimator was built without WGPU support")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enumeration_is_stable_and_non_panicking() {
        let devices = available_devices();
        for (index, device) in devices.iter().enumerate() {
            assert_eq!(device.index, index);
            assert!(!device.name.is_empty());
        }
    }
}
