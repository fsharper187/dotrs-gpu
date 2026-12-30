use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU16, Ordering};

use dotrs_gpu_pal::{PalInstance, is_vulkan_platform_supported, registered_gpu_driver};

use crate::capabilities::{AdapterInfo, AdapterKind, DeviceCapabilities, SubgroupOperations};
use crate::device::Device;
use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::types::{BackendPreference, DeviceDescriptor, InstanceDescriptor};

static NEXT_DEVICE_ID: AtomicU16 = AtomicU16::new(1);

fn alloc_device_id() -> u16 {
    let id = NEXT_DEVICE_ID.fetch_add(1, Ordering::Relaxed);
    if id == 0 {
        NEXT_DEVICE_ID.fetch_add(1, Ordering::Relaxed)
    } else {
        id
    }
}

enum InstanceBackend {
    Vulkan(PalInstance),
    BareMetal,
    Mock,
}

/// GPU バックエンドインスタンスです。
pub struct Instance {
    backend: InstanceBackend,
    adapters: Vec<AdapterInfo>,
}

impl Instance {
    /// 指定された記述子から `Instance` を作成します。
    pub fn try_create(desc: &InstanceDescriptor) -> GpuResult<Self> {
        match desc.backend {
            BackendPreference::Mock => Ok(Self::create_mock()),
            BackendPreference::BareMetal => Self::create_bare_metal(),
            BackendPreference::Vulkan => Self::create_vulkan(desc),
            BackendPreference::Auto => {
                if is_vulkan_platform_supported() {
                    Self::create_vulkan(desc)
                } else if registered_gpu_driver().is_some() {
                    Self::create_bare_metal()
                } else {
                    Err(GpuError::new(
                        GpuErrorKind::UnsupportedPlatform,
                        "この環境では利用可能な GPU バックエンドがありません",
                    ))
                }
            }
        }
    }

    fn create_vulkan(desc: &InstanceDescriptor) -> GpuResult<Self> {
        let pal = PalInstance::try_create(desc.vulkan_loader_path.as_deref(), &desc.app_name)?;
        let adapters: Vec<AdapterInfo> = pal.adapters().iter().map(AdapterInfo::from).collect();
        if adapters.is_empty() {
            return Err(GpuError::new(
                GpuErrorKind::NoSuitableAdapter,
                "利用可能な GPU アダプタが見つかりません",
            ));
        }
        Ok(Self {
            backend: InstanceBackend::Vulkan(pal),
            adapters,
        })
    }

    fn create_bare_metal() -> GpuResult<Self> {
        let drv = registered_gpu_driver().ok_or_else(|| {
            GpuError::new(
                GpuErrorKind::UnsupportedPlatform,
                "BareMetalGpuDriver が登録されていません",
            )
        })?;
        let adapter = AdapterInfo {
            index: 0,
            name: String::from(drv.adapter_name()),
            vendor_id: 0,
            device_id: 0,
            api_version_major: 1,
            api_version_minor: 3,
            api_version_patch: 0,
            driver_name: String::from("BareMetalGpuDriver"),
            driver_info: String::from("VTable"),
            kind: AdapterKind::BareMetal,
            capabilities: default_virtual_caps(),
        };
        Ok(Self {
            backend: InstanceBackend::BareMetal,
            adapters: vec![adapter],
        })
    }

    fn create_mock() -> Self {
        let adapter = AdapterInfo {
            index: 0,
            name: String::from("dotrs-gpu MockAdapter"),
            vendor_id: 0,
            device_id: 0,
            api_version_major: 1,
            api_version_minor: 3,
            api_version_patch: 0,
            driver_name: String::from("MockBackend"),
            driver_info: String::from("0.2.0"),
            kind: AdapterKind::Mock,
            capabilities: default_virtual_caps(),
        };
        Self {
            backend: InstanceBackend::Mock,
            adapters: vec![adapter],
        }
    }

    /// 検出されたアダプタ一覧を返します。
    pub fn adapters(&self) -> &[AdapterInfo] {
        &self.adapters
    }

    /// アダプタから論理 `Device` を作成します。
    pub fn try_create_device(&self, desc: &DeviceDescriptor) -> GpuResult<Device> {
        let idx = desc
            .adapter_index
            .unwrap_or_else(|| select_best_adapter(&self.adapters));
        let info = self.adapters.get(idx).ok_or_else(|| {
            GpuError::new(
                GpuErrorKind::NoSuitableAdapter,
                "指定されたアダプタ番号が範囲外です",
            )
        })?;
        let device_id = alloc_device_id();
        match &self.backend {
            InstanceBackend::Vulkan(pal) => {
                let pal_dev = pal.try_create_device(idx)?;
                Ok(Device::from_vulkan(device_id, info.clone(), pal_dev))
            }
            InstanceBackend::BareMetal => {
                let drv = registered_gpu_driver().ok_or_else(|| {
                    GpuError::new(
                        GpuErrorKind::UnsupportedPlatform,
                        "BareMetalGpuDriver が登録されていません",
                    )
                })?;
                Ok(Device::from_bare_metal(device_id, info.clone(), drv))
            }
            InstanceBackend::Mock => Ok(Device::from_mock(device_id, info.clone())),
        }
    }
}

fn select_best_adapter(adapters: &[AdapterInfo]) -> usize {
    let mut best_idx = 0usize;
    let mut best_score = 0u32;
    for (i, a) in adapters.iter().enumerate() {
        let score = match a.kind {
            AdapterKind::DiscreteGpu => 50,
            AdapterKind::IntegratedGpu => 40,
            AdapterKind::VirtualGpu => 30,
            AdapterKind::Cpu => 20,
            AdapterKind::BareMetal => 15,
            AdapterKind::Mock => 10,
            AdapterKind::Other => 5,
        };
        if score > best_score {
            best_score = score;
            best_idx = i;
        }
    }
    best_idx
}

const fn default_virtual_caps() -> DeviceCapabilities {
    DeviceCapabilities {
        shader_int64: true,
        shader_int16: true,
        storage_buffer_8bit: true,
        storage_buffer_16bit: true,
        max_compute_shared_memory_size: 32_768,
        max_compute_workgroup_invocations: 1024,
        max_compute_workgroup_size: [1024, 1024, 64],
        max_storage_buffer_range: 134_217_728,
        subgroup_size: 32,
        subgroup_supported_operations: SubgroupOperations(0xFF),
        buffer_device_address: true,
        timestamp_compute_and_graphics: true,
        timestamp_period_nanos: 1.0,
        descriptor_indexing: true,
        bindless_max_sampled_images: 1024,
        bindless_max_storage_buffers: 1024,
        draw_indirect_count: true,
        dynamic_rendering: true,
        synchronization2: true,
        timeline_semaphore: true,
        dual_source_blend: true,
        dual_source_blending: true,
        independent_blend: true,
        multi_draw_indirect: true,
        sampler_anisotropy: true,
        max_sampler_anisotropy: 16.0,
        texture_compression_bc: true,
        image_cube_array: true,
        fragment_stores_and_atomics: true,
        vertex_pipeline_stores_and_atomics: true,
        max_color_attachments: 8,
        max_image_dimension_2d: 16_384,
        max_image_dimension_3d: 2_048,
        max_image_array_layers: 2_048,
    }
}
