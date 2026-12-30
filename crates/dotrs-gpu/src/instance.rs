use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU16, Ordering};

use dotrs::System::Threading::Mutex;
use dotrs_gpu_pal::{PalInstance, is_vulkan_platform_supported, registered_gpu_driver};

use crate::capabilities::{
    AdapterInfo, AdapterKind, BindlessCapabilities, DeviceCapabilities, ExternalMemoryCapabilities,
    SubgroupOperations,
};
use crate::device::Device;
use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::SurfaceId;
use crate::surface::SurfaceDescriptor;
use crate::surface_registry::{SurfaceBackendRef, SurfaceRegistry};
use crate::types::{BackendPreference, DeviceDescriptor, InstanceDescriptor};

static NEXT_DEVICE_ID: AtomicU16 = AtomicU16::new(1);
static NEXT_INSTANCE_ID: AtomicU16 = AtomicU16::new(1);

fn alloc_device_id() -> u16 {
    let id = NEXT_DEVICE_ID.fetch_add(1, Ordering::Relaxed);
    if id == 0 {
        NEXT_DEVICE_ID.fetch_add(1, Ordering::Relaxed)
    } else {
        id
    }
}

fn alloc_instance_id() -> u16 {
    let id = NEXT_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
    if id == 0 {
        NEXT_INSTANCE_ID.fetch_add(1, Ordering::Relaxed)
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
    instance_id: u16,
    backend: InstanceBackend,
    adapters: Vec<AdapterInfo>,
    surfaces: Arc<Mutex<SurfaceRegistry>>,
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
        let instance_id = alloc_instance_id();
        let surfaces = Arc::new(Mutex::new(SurfaceRegistry::new(
            instance_id,
            SurfaceBackendRef::Vulkan(pal.clone()),
        )));
        Ok(Self {
            instance_id,
            backend: InstanceBackend::Vulkan(pal),
            adapters,
            surfaces,
        })
    }

    fn create_bare_metal() -> GpuResult<Self> {
        let drv = registered_gpu_driver().ok_or_else(|| {
            GpuError::new(
                GpuErrorKind::UnsupportedPlatform,
                "BareMetalGpuDriver が登録されていません",
            )
        })?;
        let mut caps = default_virtual_caps();
        caps.swapchain_supported = drv.supports_surface();
        caps.external_memory.bare_metal_shared = drv.supports_external_memory();
        let adapter = AdapterInfo {
            index: 0,
            name: String::from(drv.adapter_name()),
            vendor_id: 0,
            device_id: 0,
            api_version_major: 1,
            api_version_minor: 3,
            api_version_patch: 0,
            driver_version: 1,
            pipeline_cache_uuid: [0xB4; 16],
            driver_name: String::from("BareMetalGpuDriver"),
            driver_info: String::from("VTable"),
            kind: AdapterKind::BareMetal,
            capabilities: caps,
        };
        let instance_id = alloc_instance_id();
        let surfaces = Arc::new(Mutex::new(SurfaceRegistry::new(
            instance_id,
            SurfaceBackendRef::BareMetal(drv),
        )));
        Ok(Self {
            instance_id,
            backend: InstanceBackend::BareMetal,
            adapters: vec![adapter],
            surfaces,
        })
    }

    fn create_mock() -> Self {
        let adapter = AdapterInfo {
            index: 0,
            name: String::from("dotrs-gpu MockAdapter"),
            vendor_id: 0x1D07,
            device_id: 0x0100,
            api_version_major: 1,
            api_version_minor: 3,
            api_version_patch: 0,
            driver_version: 1,
            pipeline_cache_uuid: [0x42; 16],
            driver_name: String::from("MockBackend"),
            driver_info: String::from("1.0.0"),
            kind: AdapterKind::Mock,
            capabilities: default_virtual_caps(),
        };
        let instance_id = alloc_instance_id();
        let surfaces = Arc::new(Mutex::new(SurfaceRegistry::new(
            instance_id,
            SurfaceBackendRef::Mock,
        )));
        Self {
            instance_id,
            backend: InstanceBackend::Mock,
            adapters: vec![adapter],
            surfaces,
        }
    }

    /// 検出されたアダプタ一覧を返します。
    pub fn adapters(&self) -> &[AdapterInfo] {
        &self.adapters
    }

    /// OS サーフェスまたはヘッドレスサーフェスを作成し世代付き `SurfaceId` を返します。
    pub fn try_create_surface(&self, desc: &SurfaceDescriptor) -> GpuResult<SurfaceId> {
        let mut reg = self.surfaces.lock();
        reg.create_surface(self.instance_id, desc.handle)
    }

    /// サーフェスを破棄要求します（生存中・遅延回収中の子 Swapchain が完了した後に実破棄）。
    pub fn try_destroy_surface(&self, id: SurfaceId) -> GpuResult<()> {
        let mut reg = self.surfaces.lock();
        reg.destroy_surface(id)
    }

    /// 遅延破棄待機中の親 `Surface` 件数を返します。
    pub fn pending_retired_surface_count(&self) -> usize {
        let reg = self.surfaces.lock();
        reg.pending_retired_surface_count()
    }

    /// アダプタから論理 `Device` を作成します。
    pub fn try_create_device(&self, desc: &DeviceDescriptor) -> GpuResult<Device> {
        let compat_raw = if let Some(sid) = desc.compatible_surface {
            let reg = self.surfaces.lock();
            let (_uid, raw, _handle) = reg.lookup_active(sid)?;
            Some(raw)
        } else {
            None
        };
        let idx = match desc.adapter_index {
            Some(i) => i,
            None => self.select_adapter_for_surface(compat_raw)?,
        };
        let info = self.adapters.get(idx).ok_or_else(|| {
            GpuError::new(
                GpuErrorKind::NoSuitableAdapter,
                "指定されたアダプタ番号が範囲外です",
            )
        })?;
        let device_id = alloc_device_id();
        let surfaces = Arc::clone(&self.surfaces);
        match &self.backend {
            InstanceBackend::Vulkan(pal) => {
                let pal_dev = pal.try_create_device_for_surface(idx, compat_raw)?;
                Ok(Device::from_vulkan(
                    device_id,
                    info.clone(),
                    pal_dev,
                    surfaces,
                ))
            }
            InstanceBackend::BareMetal => {
                let drv = registered_gpu_driver().ok_or_else(|| {
                    GpuError::new(
                        GpuErrorKind::UnsupportedPlatform,
                        "BareMetalGpuDriver が登録されていません",
                    )
                })?;
                Ok(Device::from_bare_metal(
                    device_id,
                    info.clone(),
                    drv,
                    surfaces,
                ))
            }
            InstanceBackend::Mock => Ok(Device::from_mock(device_id, info.clone(), surfaces)),
        }
    }

    fn select_adapter_for_surface(&self, compat_raw: Option<u64>) -> GpuResult<usize> {
        let Some(surf_raw) = compat_raw else {
            return Ok(select_best_adapter(&self.adapters));
        };
        match &self.backend {
            InstanceBackend::Vulkan(pal) => {
                let mut best: Option<(usize, u32)> = None;
                for (i, a) in self.adapters.iter().enumerate() {
                    if !pal.can_adapter_present(i, surf_raw)? {
                        continue;
                    }
                    let score = adapter_kind_score(a.kind);
                    if best.is_none_or(|(_, bs)| score > bs) {
                        best = Some((i, score));
                    }
                }
                best.map(|(i, _)| i).ok_or_else(|| {
                    GpuError::new(
                        GpuErrorKind::NoSuitableAdapter,
                        "指定サーフェスへ Present 可能な Vulkan アダプタが見つかりません",
                    )
                })
            }
            _ => Ok(select_best_adapter(&self.adapters)),
        }
    }
}

fn adapter_kind_score(kind: AdapterKind) -> u32 {
    match kind {
        AdapterKind::DiscreteGpu => 50,
        AdapterKind::IntegratedGpu => 40,
        AdapterKind::VirtualGpu => 30,
        AdapterKind::Cpu => 20,
        AdapterKind::BareMetal => 15,
        AdapterKind::Mock => 10,
        AdapterKind::Other => 5,
    }
}

fn select_best_adapter(adapters: &[AdapterInfo]) -> usize {
    let mut best_idx = 0usize;
    let mut best_score = 0u32;
    for (i, a) in adapters.iter().enumerate() {
        let score = adapter_kind_score(a.kind);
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
        swapchain_supported: true,
        bindless: BindlessCapabilities {
            partially_bound: true,
            sampled_image_update_after_bind: true,
            storage_image_update_after_bind: true,
            storage_buffer_update_after_bind: true,
            update_unused_while_pending: true,
            variable_descriptor_count: true,
            runtime_descriptor_array: true,
            sampled_image_non_uniform_indexing: true,
            storage_image_non_uniform_indexing: true,
            storage_buffer_non_uniform_indexing: true,
            max_update_after_bind_descriptors_in_all_pools: 65_536,
            max_sampled_images: 16_384,
            max_storage_images: 4_096,
            max_storage_buffers: 4_096,
            max_samplers: 2_048,
        },
        external_memory: ExternalMemoryCapabilities {
            opaque_win32: false,
            d3d11_texture: false,
            d3d12_resource: false,
            opaque_fd: false,
            dma_buf: false,
            bare_metal_shared: true,
        },
    }
}
