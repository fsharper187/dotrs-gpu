use alloc::string::String;

use dotrs_gpu_pal::{
    PalAdapterInfo, PalAdapterKind, PalBindlessCapabilities, PalCapabilities,
    PalExternalMemoryCapabilities, PalQueueRole,
};

/// Descriptor Indexing / Bindless 細粒度機能サポート状況です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct BindlessCapabilities {
    pub partially_bound: bool,
    pub sampled_image_update_after_bind: bool,
    pub storage_image_update_after_bind: bool,
    pub storage_buffer_update_after_bind: bool,
    pub update_unused_while_pending: bool,
    pub variable_descriptor_count: bool,
    pub runtime_descriptor_array: bool,
    pub sampled_image_non_uniform_indexing: bool,
    pub storage_image_non_uniform_indexing: bool,
    pub storage_buffer_non_uniform_indexing: bool,
    pub max_update_after_bind_descriptors_in_all_pools: u32,
    pub max_sampled_images: u32,
    pub max_storage_images: u32,
    pub max_storage_buffers: u32,
    pub max_samplers: u32,
}

impl From<PalBindlessCapabilities> for BindlessCapabilities {
    fn from(c: PalBindlessCapabilities) -> Self {
        Self {
            partially_bound: c.partially_bound,
            sampled_image_update_after_bind: c.sampled_image_update_after_bind,
            storage_image_update_after_bind: c.storage_image_update_after_bind,
            storage_buffer_update_after_bind: c.storage_buffer_update_after_bind,
            update_unused_while_pending: c.update_unused_while_pending,
            variable_descriptor_count: c.variable_descriptor_count,
            runtime_descriptor_array: c.runtime_descriptor_array,
            sampled_image_non_uniform_indexing: c.sampled_image_non_uniform_indexing,
            storage_image_non_uniform_indexing: c.storage_image_non_uniform_indexing,
            storage_buffer_non_uniform_indexing: c.storage_buffer_non_uniform_indexing,
            max_update_after_bind_descriptors_in_all_pools: c
                .max_update_after_bind_descriptors_in_all_pools,
            max_sampled_images: c.max_sampled_images,
            max_storage_images: c.max_storage_images,
            max_storage_buffers: c.max_storage_buffers,
            max_samplers: c.max_samplers,
        }
    }
}

/// 外部メモリ連携（External Memory Interop）の対応ハンドル種別情報です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ExternalMemoryCapabilities {
    pub opaque_win32: bool,
    pub d3d11_texture: bool,
    pub d3d12_resource: bool,
    pub opaque_fd: bool,
    pub dma_buf: bool,
    pub bare_metal_shared: bool,
}

impl From<PalExternalMemoryCapabilities> for ExternalMemoryCapabilities {
    fn from(c: PalExternalMemoryCapabilities) -> Self {
        Self {
            opaque_win32: c.opaque_win32,
            d3d11_texture: c.d3d11_texture,
            d3d12_resource: c.d3d12_resource,
            opaque_fd: c.opaque_fd,
            dma_buf: c.dma_buf,
            bare_metal_shared: c.bare_metal_shared,
        }
    }
}

/// アダプタ種別です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AdapterKind {
    DiscreteGpu,
    IntegratedGpu,
    VirtualGpu,
    Cpu,
    Mock,
    BareMetal,
    Other,
}

impl From<PalAdapterKind> for AdapterKind {
    fn from(k: PalAdapterKind) -> Self {
        match k {
            PalAdapterKind::DiscreteGpu => Self::DiscreteGpu,
            PalAdapterKind::IntegratedGpu => Self::IntegratedGpu,
            PalAdapterKind::VirtualGpu => Self::VirtualGpu,
            PalAdapterKind::Cpu => Self::Cpu,
            PalAdapterKind::Other => Self::Other,
        }
    }
}

/// マルチキュー役割分類です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QueueRole {
    Unified,
    AsyncCompute,
    DedicatedTransfer,
}

impl QueueRole {
    pub(crate) const fn to_pal(self) -> PalQueueRole {
        match self {
            Self::Unified => PalQueueRole::Unified,
            Self::AsyncCompute => PalQueueRole::AsyncCompute,
            Self::DedicatedTransfer => PalQueueRole::DedicatedTransfer,
        }
    }
}

/// Subgroup（Warp / Wave）対応演算ビットフラグです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct SubgroupOperations(pub u32);

impl SubgroupOperations {
    pub const BASIC: u32 = 0x01;
    pub const VOTE: u32 = 0x02;
    pub const ARITHMETIC: u32 = 0x04;
    pub const BALLOT: u32 = 0x08;
    pub const SHUFFLE: u32 = 0x10;
    pub const SHUFFLE_RELATIVE: u32 = 0x20;
    pub const CLUSTERED: u32 = 0x40;
    pub const QUAD: u32 = 0x80;

    /// 指定演算に対応しているかを返します。
    pub const fn contains(self, flag: u32) -> bool {
        (self.0 & flag) == flag
    }
}

/// デバイスの機能・制限詳細です（GPGPU ＆ ゲームエンジン / GUI 拡張布石）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeviceCapabilities {
    pub shader_int64: bool,
    pub shader_int16: bool,
    pub storage_buffer_8bit: bool,
    pub storage_buffer_16bit: bool,
    pub max_compute_shared_memory_size: u32,
    pub max_compute_workgroup_invocations: u32,
    pub max_compute_workgroup_size: [u32; 3],
    pub max_storage_buffer_range: u32,
    pub subgroup_size: u32,
    pub subgroup_supported_operations: SubgroupOperations,
    pub buffer_device_address: bool,
    pub timestamp_compute_and_graphics: bool,
    pub timestamp_period_nanos: f32,
    pub descriptor_indexing: bool,
    pub bindless_max_sampled_images: u32,
    pub bindless_max_storage_buffers: u32,
    pub draw_indirect_count: bool,
    pub dynamic_rendering: bool,
    pub synchronization2: bool,
    pub timeline_semaphore: bool,
    pub dual_source_blend: bool,
    pub dual_source_blending: bool,
    pub independent_blend: bool,
    pub multi_draw_indirect: bool,
    pub sampler_anisotropy: bool,
    pub max_sampler_anisotropy: f32,
    pub texture_compression_bc: bool,
    pub image_cube_array: bool,
    pub fragment_stores_and_atomics: bool,
    pub vertex_pipeline_stores_and_atomics: bool,
    pub max_color_attachments: u32,
    pub max_image_dimension_2d: u32,
    pub max_image_dimension_3d: u32,
    pub max_image_array_layers: u32,
    pub swapchain_supported: bool,
    pub bindless: BindlessCapabilities,
    pub external_memory: ExternalMemoryCapabilities,
}

impl From<PalCapabilities> for DeviceCapabilities {
    fn from(c: PalCapabilities) -> Self {
        Self {
            shader_int64: c.shader_int64,
            shader_int16: c.shader_int16,
            storage_buffer_8bit: c.storage_buffer_8bit,
            storage_buffer_16bit: c.storage_buffer_16bit,
            max_compute_shared_memory_size: c.max_compute_shared_memory_size,
            max_compute_workgroup_invocations: c.max_compute_workgroup_invocations,
            max_compute_workgroup_size: c.max_compute_workgroup_size,
            max_storage_buffer_range: c.max_storage_buffer_range,
            subgroup_size: c.subgroup_size,
            subgroup_supported_operations: SubgroupOperations(c.subgroup_supported_operations),
            buffer_device_address: c.buffer_device_address,
            timestamp_compute_and_graphics: c.timestamp_compute_and_graphics,
            timestamp_period_nanos: c.timestamp_period_nanos,
            descriptor_indexing: c.descriptor_indexing,
            bindless_max_sampled_images: c.bindless_max_sampled_images,
            bindless_max_storage_buffers: c.bindless_max_storage_buffers,
            draw_indirect_count: c.draw_indirect_count,
            dynamic_rendering: c.dynamic_rendering,
            synchronization2: c.synchronization2,
            timeline_semaphore: c.timeline_semaphore,
            dual_source_blend: c.dual_source_blend,
            dual_source_blending: c.dual_source_blending,
            independent_blend: c.independent_blend,
            multi_draw_indirect: c.multi_draw_indirect,
            sampler_anisotropy: c.sampler_anisotropy,
            max_sampler_anisotropy: c.max_sampler_anisotropy,
            texture_compression_bc: c.texture_compression_bc,
            image_cube_array: c.image_cube_array,
            fragment_stores_and_atomics: c.fragment_stores_and_atomics,
            vertex_pipeline_stores_and_atomics: c.vertex_pipeline_stores_and_atomics,
            max_color_attachments: c.max_color_attachments,
            max_image_dimension_2d: c.max_image_dimension_2d,
            max_image_dimension_3d: c.max_image_dimension_3d,
            max_image_array_layers: c.max_image_array_layers,
            swapchain_supported: c.swapchain_supported,
            bindless: BindlessCapabilities::from(c.bindless),
            external_memory: ExternalMemoryCapabilities::from(c.external_memory),
        }
    }
}

/// 検出された物理 GPU または仮想アダプタの公開情報です。
#[derive(Clone, Debug, PartialEq)]
pub struct AdapterInfo {
    pub index: usize,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub api_version_major: u32,
    pub api_version_minor: u32,
    pub api_version_patch: u32,
    pub driver_version: u32,
    pub pipeline_cache_uuid: [u8; 16],
    pub driver_name: String,
    pub driver_info: String,
    pub kind: AdapterKind,
    pub capabilities: DeviceCapabilities,
}

impl From<&PalAdapterInfo> for AdapterInfo {
    fn from(info: &PalAdapterInfo) -> Self {
        Self {
            index: info.index,
            name: info.name.clone(),
            vendor_id: info.vendor_id,
            device_id: info.device_id,
            api_version_major: (info.api_version >> 22) & 0x7F,
            api_version_minor: (info.api_version >> 12) & 0x3FF,
            api_version_patch: info.api_version & 0xFFF,
            driver_version: info.driver_version,
            pipeline_cache_uuid: info.pipeline_cache_uuid,
            driver_name: info.driver_name.clone(),
            driver_info: info.driver_info.clone(),
            kind: AdapterKind::from(info.kind),
            capabilities: DeviceCapabilities::from(info.capabilities),
        }
    }
}
