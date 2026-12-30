/// Descriptor Indexing / Bindless 細粒度機能サポート状況です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PalBindlessCapabilities {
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

/// 外部メモリ（External Memory Interop）の対応ハンドル種別フラグです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PalExternalMemoryCapabilities {
    pub opaque_win32: bool,
    pub d3d11_texture: bool,
    pub d3d12_resource: bool,
    pub opaque_fd: bool,
    pub dma_buf: bool,
    pub bare_metal_shared: bool,
}

/// 外部メモリハンドル種別です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalExternalMemoryHandleKind {
    OpaqueWin32,
    D3d11Texture,
    D3d12Resource,
    OpaqueFd,
    DmaBuf,
    BareMetalShared,
}

/// OS 非依存の整数ベース外部メモリハンドル記述子です（浮動小数点ゼロ）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalExternalMemoryHandle {
    Win32 {
        kind: PalExternalMemoryHandleKind,
        handle: usize,
    },
    Fd {
        kind: PalExternalMemoryHandleKind,
        fd: i32,
    },
    BareMetal {
        token: u64,
        size: u64,
    },
}

/// Vulkan `VkDescriptorBindingFlagBits` 厳密準拠のバインディングフラグです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct PalBindingFlags(pub u32);

impl PalBindingFlags {
    pub const NONE: u32 = 0;
    pub const UPDATE_AFTER_BIND: u32 = 0x0000_0001;
    pub const UPDATE_UNUSED_WHILE_PENDING: u32 = 0x0000_0002;
    pub const PARTIALLY_BOUND: u32 = 0x0000_0004;
    pub const VARIABLE_DESCRIPTOR_COUNT: u32 = 0x0000_0008;
}
