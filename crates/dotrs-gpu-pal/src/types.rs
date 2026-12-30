use alloc::string::String;
use alloc::vec::Vec;

use crate::types_ext::{PalBindlessCapabilities, PalExternalMemoryCapabilities};
use crate::types_gfx::{
    PalBufferImageCopy, PalImageBarrier, PalImageCopy, PalImageLayout, PalIndexType, PalRect2D,
    PalRenderPassDesc, PalViewport,
};

/// 物理 GPU アダプタ種別です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalAdapterKind {
    DiscreteGpu,
    IntegratedGpu,
    VirtualGpu,
    Cpu,
    Other,
}

/// キューの役割分類です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalQueueRole {
    Unified,
    AsyncCompute,
    DedicatedTransfer,
}

/// バッファ用途ビットフラグです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct PalBufferUsage(pub u32);

impl PalBufferUsage {
    pub const TRANSFER_SRC: u32 = 0x0000_0001;
    pub const TRANSFER_DST: u32 = 0x0000_0002;
    pub const UNIFORM_BUFFER: u32 = 0x0000_0010;
    pub const STORAGE_BUFFER: u32 = 0x0000_0020;
    pub const INDEX_BUFFER: u32 = 0x0000_0040;
    pub const VERTEX_BUFFER: u32 = 0x0000_0080;
    pub const INDIRECT_BUFFER: u32 = 0x0000_0100;
    pub const SHADER_DEVICE_ADDRESS: u32 = 0x0002_0000;

    /// 指定フラグが含まれているかを返します。
    pub const fn contains(self, flag: u32) -> bool {
        (self.0 & flag) == flag
    }
}

/// シェーダステージビットフラグです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct PalShaderStage(pub u32);

impl PalShaderStage {
    pub const VERTEX: u32 = 0x0000_0001;
    pub const FRAGMENT: u32 = 0x0000_0010;
    pub const COMPUTE: u32 = 0x0000_0020;
    pub const ALL: u32 = 0x7FFF_FFFF;
}

/// デスクリプタ種別です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalDescriptorType {
    Sampler,
    CombinedImageSampler,
    SampledImage,
    StorageImage,
    UniformBuffer,
    StorageBuffer,
}

/// パイプラインステージ 64-bit ビットフラグ（Synchronization2 互換）です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct PalPipelineStage(pub u64);

impl PalPipelineStage {
    pub const NONE: u64 = 0;
    pub const TOP_OF_PIPE: u64 = 1u64 << 0;
    pub const DRAW_INDIRECT: u64 = 1u64 << 1;
    pub const VERTEX_INPUT: u64 = 1u64 << 2;
    pub const VERTEX_SHADER: u64 = 1u64 << 3;
    pub const FRAGMENT_SHADER: u64 = 1u64 << 7;
    pub const EARLY_FRAGMENT_TESTS: u64 = 1u64 << 8;
    pub const LATE_FRAGMENT_TESTS: u64 = 1u64 << 9;
    pub const COLOR_ATTACHMENT_OUTPUT: u64 = 1u64 << 10;
    pub const COMPUTE_SHADER: u64 = 1u64 << 11;
    pub const ALL_TRANSFER: u64 = 1u64 << 12;
    pub const BOTTOM_OF_PIPE: u64 = 1u64 << 13;
    pub const HOST: u64 = 1u64 << 14;
    pub const ALL_GRAPHICS: u64 = 1u64 << 15;
    pub const ALL_COMMANDS: u64 = 1u64 << 16;
}

/// メモリアクセス 64-bit ビットフラグ（Synchronization2 互換）です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct PalAccessFlags(pub u64);

impl PalAccessFlags {
    pub const NONE: u64 = 0;
    pub const INDIRECT_COMMAND_READ: u64 = 1u64 << 0;
    pub const INDEX_READ: u64 = 1u64 << 1;
    pub const VERTEX_ATTRIBUTE_READ: u64 = 1u64 << 2;
    pub const UNIFORM_READ: u64 = 1u64 << 3;
    pub const INPUT_ATTACHMENT_READ: u64 = 1u64 << 4;
    pub const SHADER_READ: u64 = 1u64 << 5;
    pub const SHADER_WRITE: u64 = 1u64 << 6;
    pub const COLOR_ATTACHMENT_READ: u64 = 1u64 << 7;
    pub const COLOR_ATTACHMENT_WRITE: u64 = 1u64 << 8;
    pub const DEPTH_STENCIL_ATTACHMENT_READ: u64 = 1u64 << 9;
    pub const DEPTH_STENCIL_ATTACHMENT_WRITE: u64 = 1u64 << 10;
    pub const TRANSFER_READ: u64 = 1u64 << 11;
    pub const TRANSFER_WRITE: u64 = 1u64 << 12;
    pub const HOST_READ: u64 = 1u64 << 13;
    pub const HOST_WRITE: u64 = 1u64 << 14;
    pub const MEMORY_READ: u64 = 1u64 << 15;
    pub const MEMORY_WRITE: u64 = 1u64 << 16;
}

/// タイムスタンプ書き込みステージです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalTimestampStage {
    TopOfPipe,
    ComputeShader,
    AllTransfer,
    BottomOfPipe,
}

/// 物理デバイスの機能・上限情報です。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PalCapabilities {
    pub shader_int64: bool,
    pub shader_int16: bool,
    pub storage_buffer_8bit: bool,
    pub storage_buffer_16bit: bool,
    pub max_compute_shared_memory_size: u32,
    pub max_compute_workgroup_invocations: u32,
    pub max_compute_workgroup_size: [u32; 3],
    pub max_storage_buffer_range: u32,
    pub max_push_constants_size: u32,
    pub subgroup_size: u32,
    pub subgroup_supported_operations: u32,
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
    pub min_storage_buffer_offset_alignment: u64,
    pub min_uniform_buffer_offset_alignment: u64,
    pub optimal_buffer_copy_offset_alignment: u64,
    pub optimal_buffer_copy_row_pitch_alignment: u64,
    pub non_coherent_atom_size: u64,
    pub timestamp_valid_bits: u32,
    pub swapchain_supported: bool,
    pub bindless: PalBindlessCapabilities,
    pub external_memory: PalExternalMemoryCapabilities,
}

impl Default for PalCapabilities {
    fn default() -> Self {
        Self {
            shader_int64: false,
            shader_int16: false,
            storage_buffer_8bit: false,
            storage_buffer_16bit: false,
            max_compute_shared_memory_size: 16_384,
            max_compute_workgroup_invocations: 128,
            max_compute_workgroup_size: [128, 128, 64],
            max_storage_buffer_range: 134_217_728,
            max_push_constants_size: 128,
            subgroup_size: 32,
            subgroup_supported_operations: 0,
            buffer_device_address: false,
            timestamp_compute_and_graphics: false,
            timestamp_period_nanos: 1.0,
            descriptor_indexing: false,
            bindless_max_sampled_images: 0,
            bindless_max_storage_buffers: 0,
            draw_indirect_count: false,
            dynamic_rendering: false,
            synchronization2: false,
            timeline_semaphore: false,
            dual_source_blend: false,
            dual_source_blending: false,
            independent_blend: false,
            multi_draw_indirect: false,
            sampler_anisotropy: false,
            max_sampler_anisotropy: 1.0,
            texture_compression_bc: false,
            image_cube_array: false,
            fragment_stores_and_atomics: false,
            vertex_pipeline_stores_and_atomics: false,
            max_color_attachments: 4,
            max_image_dimension_2d: 4_096,
            max_image_dimension_3d: 256,
            max_image_array_layers: 256,
            min_storage_buffer_offset_alignment: 256,
            min_uniform_buffer_offset_alignment: 256,
            optimal_buffer_copy_offset_alignment: 4,
            optimal_buffer_copy_row_pitch_alignment: 4,
            non_coherent_atom_size: 256,
            timestamp_valid_bits: 0,
            swapchain_supported: false,
            bindless: PalBindlessCapabilities::default(),
            external_memory: PalExternalMemoryCapabilities::default(),
        }
    }
}

/// メモリタイプ記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalMemoryType {
    pub index: u32,
    pub property_flags: u32,
    pub heap_index: u32,
    pub heap_size: u64,
}

impl PalMemoryType {
    pub const DEVICE_LOCAL: u32 = 0x01;
    pub const HOST_VISIBLE: u32 = 0x02;
    pub const HOST_COHERENT: u32 = 0x04;
    pub const HOST_CACHED: u32 = 0x08;
}

/// キューファミリ情報です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalQueueFamilyInfo {
    pub index: u32,
    pub queue_flags: u32,
    pub queue_count: u32,
    pub timestamp_valid_bits: u32,
}

impl PalQueueFamilyInfo {
    pub const GRAPHICS: u32 = 0x01;
    pub const COMPUTE: u32 = 0x02;
    pub const TRANSFER: u32 = 0x04;
}

/// 物理アダプタの公開情報です。
#[derive(Clone, Debug, PartialEq)]
pub struct PalAdapterInfo {
    pub index: usize,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub api_version: u32,
    pub driver_version: u32,
    pub pipeline_cache_uuid: [u8; 16],
    pub driver_name: String,
    pub driver_info: String,
    pub kind: PalAdapterKind,
    pub capabilities: PalCapabilities,
    pub memory_types: Vec<PalMemoryType>,
    pub queue_families: Vec<PalQueueFamilyInfo>,
}

/// バッファ生成記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalBufferDesc {
    pub size: u64,
    pub usage: PalBufferUsage,
    pub concurrent_sharing: bool,
}

/// デスクリプタセットレイアウトの単一バインディング定義です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalBindingDesc {
    pub binding: u32,
    pub descriptor_type: PalDescriptorType,
    pub count: u32,
    pub stage_flags: PalShaderStage,
    pub binding_flags: u32,
}

/// バッファバインディング更新エントリです。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalBufferBindEntry {
    pub binding: u32,
    pub descriptor_type: PalDescriptorType,
    pub buffer: u64,
    pub offset: u64,
    pub range: u64,
}

/// グローバルメモリバリア記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalMemoryBarrier {
    pub src_stage: PalPipelineStage,
    pub src_access: PalAccessFlags,
    pub dst_stage: PalPipelineStage,
    pub dst_access: PalAccessFlags,
}

/// バッファメモリバリア記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalBufferBarrier {
    pub src_stage: PalPipelineStage,
    pub src_access: PalAccessFlags,
    pub dst_stage: PalPipelineStage,
    pub dst_access: PalAccessFlags,
    pub buffer: u64,
    pub offset: u64,
    pub size: u64,
}

/// 抽象化されたコマンド記録命令です。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PalCommand {
    BindComputePipeline {
        pipeline: u64,
    },
    BindDescriptorSet {
        layout: u64,
        set_index: u32,
        descriptor_set: u64,
    },
    PushConstants {
        layout: u64,
        stages: PalShaderStage,
        offset: u32,
        data: Vec<u8>,
    },
    Dispatch {
        x: u32,
        y: u32,
        z: u32,
    },
    DispatchIndirect {
        buffer: u64,
        offset: u64,
    },
    CopyBuffer {
        src: u64,
        src_offset: u64,
        dst: u64,
        dst_offset: u64,
        size: u64,
    },
    FillBuffer {
        buffer: u64,
        offset: u64,
        size: u64,
        value: u32,
    },
    MemoryBarrier(PalMemoryBarrier),
    BufferBarrier(PalBufferBarrier),
    ResetQueryPool {
        pool: u64,
        first_query: u32,
        query_count: u32,
    },
    WriteTimestamp {
        pool: u64,
        stage: PalTimestampStage,
        query: u32,
    },
    ImageBarriers(Vec<PalImageBarrier>),
    CopyBufferToImage {
        src_buffer: u64,
        dst_image: u64,
        dst_layout: PalImageLayout,
        regions: Vec<PalBufferImageCopy>,
    },
    CopyImageToBuffer {
        src_image: u64,
        src_layout: PalImageLayout,
        dst_buffer: u64,
        regions: Vec<PalBufferImageCopy>,
    },
    CopyImageToImage {
        src_image: u64,
        src_layout: PalImageLayout,
        dst_image: u64,
        dst_layout: PalImageLayout,
        regions: Vec<PalImageCopy>,
    },
    BeginRendering(PalRenderPassDesc),
    EndRendering,
    BindGraphicsPipeline {
        pipeline: u64,
    },
    BindGraphicsDescriptorSet {
        layout: u64,
        set_index: u32,
        descriptor_set: u64,
    },
    SetViewport(PalViewport),
    SetScissor(PalRect2D),
    SetBlendConstants([u32; 4]),
    SetStencilReference(u32),
    BindVertexBuffer {
        slot: u32,
        buffer: u64,
        offset: u64,
    },
    BindIndexBuffer {
        buffer: u64,
        offset: u64,
        index_type: PalIndexType,
    },
    Draw {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
    DrawIndirect {
        buffer: u64,
        offset: u64,
        draw_count: u32,
        stride: u32,
    },
    DrawIndexedIndirect {
        buffer: u64,
        offset: u64,
        draw_count: u32,
        stride: u32,
    },
    DrawIndirectCount {
        buffer: u64,
        offset: u64,
        count_buffer: u64,
        count_offset: u64,
        max_draw_count: u32,
        stride: u32,
    },
    DrawIndexedIndirectCount {
        buffer: u64,
        offset: u64,
        count_buffer: u64,
        count_offset: u64,
        max_draw_count: u32,
        stride: u32,
    },
}
