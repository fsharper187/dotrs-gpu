use alloc::string::String;

use dotrs_gpu_pal::{
    PalAccessFlags, PalBufferUsage, PalDescriptorType, PalPipelineStage, PalShaderStage,
    PalTimestampStage,
};

use crate::handle::{
    BindGroupLayoutId, BufferId, PipelineCacheId, SamplerId, ShaderModuleId, SurfaceId,
    TextureViewId,
};
use crate::texture::TextureLayout;

/// 利用するバックエンド選択方針です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BackendPreference {
    Auto,
    Vulkan,
    BareMetal,
    Mock,
}

/// `Instance` 作成時の記述子です。
#[derive(Clone, Debug)]
pub struct InstanceDescriptor {
    pub app_name: String,
    pub backend: BackendPreference,
    pub vulkan_loader_path: Option<String>,
}

impl InstanceDescriptor {
    /// 既定構成（自動選択・システムローダ）の記述子を生成します。
    pub fn new(app_name: impl Into<String>) -> Self {
        Self {
            app_name: app_name.into(),
            backend: BackendPreference::Auto,
            vulkan_loader_path: None,
        }
    }

    /// バックエンド選択方針を設定します。
    pub fn with_backend(mut self, backend: BackendPreference) -> Self {
        self.backend = backend;
        self
    }

    /// Vulkan ローダのカスタム共有ライブラリパスを設定します（縮退テスト等）。
    pub fn with_vulkan_loader_path(mut self, path: impl Into<String>) -> Self {
        self.vulkan_loader_path = Some(path.into());
        self
    }
}

/// `Device` 作成時の記述子です。
#[derive(Clone, Copy, Debug, Default)]
pub struct DeviceDescriptor {
    pub adapter_index: Option<usize>,
    pub compatible_surface: Option<SurfaceId>,
}

impl DeviceDescriptor {
    /// 既定アダプタ自動選択の記述子を生成します。
    pub const fn new() -> Self {
        Self {
            adapter_index: None,
            compatible_surface: None,
        }
    }

    /// 使用するアダプタ番号を明示指定します。
    pub const fn with_adapter_index(mut self, index: usize) -> Self {
        self.adapter_index = Some(index);
        self
    }

    /// Present 互換性を要求するサーフェスを指定します。
    pub const fn with_compatible_surface(mut self, surface: SurfaceId) -> Self {
        self.compatible_surface = Some(surface);
        self
    }
}

/// バッファ用途ビットフラグです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct BufferUsage(pub u32);

impl BufferUsage {
    pub const COPY_SRC: Self = Self(PalBufferUsage::TRANSFER_SRC);
    pub const COPY_DST: Self = Self(PalBufferUsage::TRANSFER_DST);
    pub const UNIFORM: Self = Self(PalBufferUsage::UNIFORM_BUFFER);
    pub const STORAGE: Self = Self(PalBufferUsage::STORAGE_BUFFER);
    pub const INDEX: Self = Self(PalBufferUsage::INDEX_BUFFER);
    pub const VERTEX: Self = Self(PalBufferUsage::VERTEX_BUFFER);
    pub const INDIRECT: Self = Self(PalBufferUsage::INDIRECT_BUFFER);
    pub const SHADER_DEVICE_ADDRESS: Self = Self(PalBufferUsage::SHADER_DEVICE_ADDRESS);

    /// 用途フラグを結合します。
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// 指定フラグが含まれているかを返します。
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub(crate) const fn to_pal(self) -> PalBufferUsage {
        PalBufferUsage(self.0)
    }
}

/// メモリ配置ヒントです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryLocation {
    GpuOnly,
    CpuToGpu,
    GpuToCpu,
}

/// バッファ作成記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferDescriptor {
    pub size: u64,
    pub usage: BufferUsage,
    pub location: MemoryLocation,
    pub dedicated: bool,
    pub concurrent_queue_sharing: bool,
}

impl BufferDescriptor {
    /// 新しいバッファ記述子を生成します。
    pub const fn new(size: u64, usage: BufferUsage, location: MemoryLocation) -> Self {
        Self {
            size,
            usage,
            location,
            dedicated: false,
            concurrent_queue_sharing: false,
        }
    }

    /// 大口・専用メモリブロック確保を明示指定します。
    pub const fn with_dedicated(mut self, dedicated: bool) -> Self {
        self.dedicated = dedicated;
        self
    }

    /// 異種キューファミリ間での同時共有（`VK_SHARING_MODE_CONCURRENT`）を有効化します。
    pub const fn with_concurrent_queue_sharing(mut self, enabled: bool) -> Self {
        self.concurrent_queue_sharing = enabled;
        self
    }
}

/// シェーダステージビットフラグです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct ShaderStage(pub u32);

impl ShaderStage {
    pub const VERTEX: Self = Self(PalShaderStage::VERTEX);
    pub const FRAGMENT: Self = Self(PalShaderStage::FRAGMENT);
    pub const COMPUTE: Self = Self(PalShaderStage::COMPUTE);
    pub const ALL: Self = Self(PalShaderStage::ALL);

    /// シェーダステージを結合します。
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// 指定ステージが含まれているかを返します。
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub(crate) const fn to_pal(self) -> PalShaderStage {
        PalShaderStage(self.0)
    }
}

/// 仕様書表記互換エイリアスです。
pub type ShaderStages = ShaderStage;

/// デスクリプタ種別です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DescriptorType {
    Sampler,
    CombinedImageSampler,
    SampledImage,
    StorageImage,
    UniformBuffer,
    StorageBuffer,
}

impl DescriptorType {
    pub(crate) const fn to_pal(self) -> PalDescriptorType {
        match self {
            Self::Sampler => PalDescriptorType::Sampler,
            Self::CombinedImageSampler => PalDescriptorType::CombinedImageSampler,
            Self::SampledImage => PalDescriptorType::SampledImage,
            Self::StorageImage => PalDescriptorType::StorageImage,
            Self::UniformBuffer => PalDescriptorType::UniformBuffer,
            Self::StorageBuffer => PalDescriptorType::StorageBuffer,
        }
    }
}

/// Bindless 対応のデスクリプタバインディングフラグです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct BindingFlags(pub u32);

impl BindingFlags {
    pub const NONE: Self = Self(0);
    pub const UPDATE_AFTER_BIND: Self = Self(0x0000_0001);
    pub const UPDATE_UNUSED_WHILE_PENDING: Self = Self(0x0000_0002);
    pub const PARTIALLY_BOUND: Self = Self(0x0000_0004);
    pub const VARIABLE_DESCRIPTOR_COUNT: Self = Self(0x0000_0008);

    /// フラグを結合します。
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// バインドグループレイアウトの単一項目です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindGroupLayoutEntry {
    pub binding: u32,
    pub descriptor_type: DescriptorType,
    pub count: u32,
    pub visibility: ShaderStage,
    pub flags: BindingFlags,
}

/// バインドグループレイアウト記述子です。
#[derive(Clone, Copy, Debug)]
pub struct BindGroupLayoutDescriptor<'a> {
    pub entries: &'a [BindGroupLayoutEntry],
}

/// バインドグループ更新エントリです（全ステージ Buffer / Texture / Sampler 対応）。
#[derive(Clone, Copy, Debug)]
pub enum BindGroupEntry {
    Buffer {
        binding: u32,
        descriptor_type: DescriptorType,
        buffer: BufferId,
        offset: u64,
        range: u64,
    },
    SampledTexture {
        binding: u32,
        view: TextureViewId,
        layout: TextureLayout,
    },
    StorageTexture {
        binding: u32,
        view: TextureViewId,
    },
    Sampler {
        binding: u32,
        sampler: SamplerId,
    },
    CombinedImageSampler {
        binding: u32,
        view: TextureViewId,
        sampler: SamplerId,
        layout: TextureLayout,
    },
}

/// バインドグループ作成記述子です。
#[derive(Clone, Copy, Debug)]
pub struct BindGroupDescriptor<'a> {
    pub layout: BindGroupLayoutId,
    pub entries: &'a [BindGroupEntry],
}

/// Compute パイプライン作成記述子です。
#[derive(Clone, Copy, Debug)]
pub struct ComputePipelineDescriptor<'a> {
    pub layouts: &'a [BindGroupLayoutId],
    pub push_constant_size: u32,
    pub shader: ShaderModuleId,
    pub entry_point: &'a str,
    pub cache: Option<PipelineCacheId>,
}

impl<'a> ComputePipelineDescriptor<'a> {
    /// 既定（キャッシュ未指定）の Compute パイプライン記述子を作成します。
    pub const fn new(
        layouts: &'a [BindGroupLayoutId],
        push_constant_size: u32,
        shader: ShaderModuleId,
        entry_point: &'a str,
    ) -> Self {
        Self {
            layouts,
            push_constant_size,
            shader,
            entry_point,
            cache: None,
        }
    }

    /// 使用する `PipelineCacheId` を指定します。
    pub const fn with_cache(mut self, cache: PipelineCacheId) -> Self {
        self.cache = Some(cache);
        self
    }
}

/// パイプラインステージビットフラグ（Synchronization2）です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct PipelineStage(pub u64);

impl PipelineStage {
    pub const NONE: Self = Self(PalPipelineStage::NONE);
    pub const TOP_OF_PIPE: Self = Self(PalPipelineStage::TOP_OF_PIPE);
    pub const DRAW_INDIRECT: Self = Self(PalPipelineStage::DRAW_INDIRECT);
    pub const VERTEX_INPUT: Self = Self(PalPipelineStage::VERTEX_INPUT);
    pub const VERTEX_SHADER: Self = Self(PalPipelineStage::VERTEX_SHADER);
    pub const FRAGMENT_SHADER: Self = Self(PalPipelineStage::FRAGMENT_SHADER);
    pub const EARLY_FRAGMENT_TESTS: Self = Self(PalPipelineStage::EARLY_FRAGMENT_TESTS);
    pub const LATE_FRAGMENT_TESTS: Self = Self(PalPipelineStage::LATE_FRAGMENT_TESTS);
    pub const COLOR_ATTACHMENT_OUTPUT: Self = Self(PalPipelineStage::COLOR_ATTACHMENT_OUTPUT);
    pub const COMPUTE_SHADER: Self = Self(PalPipelineStage::COMPUTE_SHADER);
    pub const ALL_TRANSFER: Self = Self(PalPipelineStage::ALL_TRANSFER);
    pub const BOTTOM_OF_PIPE: Self = Self(PalPipelineStage::BOTTOM_OF_PIPE);
    pub const HOST: Self = Self(PalPipelineStage::HOST);
    pub const ALL_GRAPHICS: Self = Self(PalPipelineStage::ALL_GRAPHICS);
    pub const ALL_COMMANDS: Self = Self(PalPipelineStage::ALL_COMMANDS);

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub(crate) const fn to_pal(self) -> PalPipelineStage {
        PalPipelineStage(self.0)
    }
}

/// メモリアクセスビットフラグ（Synchronization2）です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct AccessFlags(pub u64);

impl AccessFlags {
    pub const NONE: Self = Self(PalAccessFlags::NONE);
    pub const INDIRECT_COMMAND_READ: Self = Self(PalAccessFlags::INDIRECT_COMMAND_READ);
    pub const INDEX_READ: Self = Self(PalAccessFlags::INDEX_READ);
    pub const VERTEX_ATTRIBUTE_READ: Self = Self(PalAccessFlags::VERTEX_ATTRIBUTE_READ);
    pub const UNIFORM_READ: Self = Self(PalAccessFlags::UNIFORM_READ);
    pub const INPUT_ATTACHMENT_READ: Self = Self(PalAccessFlags::INPUT_ATTACHMENT_READ);
    pub const SHADER_READ: Self = Self(PalAccessFlags::SHADER_READ);
    pub const SHADER_WRITE: Self = Self(PalAccessFlags::SHADER_WRITE);
    pub const COLOR_ATTACHMENT_READ: Self = Self(PalAccessFlags::COLOR_ATTACHMENT_READ);
    pub const COLOR_ATTACHMENT_WRITE: Self = Self(PalAccessFlags::COLOR_ATTACHMENT_WRITE);
    pub const DEPTH_STENCIL_ATTACHMENT_READ: Self =
        Self(PalAccessFlags::DEPTH_STENCIL_ATTACHMENT_READ);
    pub const DEPTH_STENCIL_ATTACHMENT_WRITE: Self =
        Self(PalAccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE);
    pub const TRANSFER_READ: Self = Self(PalAccessFlags::TRANSFER_READ);
    pub const TRANSFER_WRITE: Self = Self(PalAccessFlags::TRANSFER_WRITE);
    pub const HOST_READ: Self = Self(PalAccessFlags::HOST_READ);
    pub const HOST_WRITE: Self = Self(PalAccessFlags::HOST_WRITE);
    pub const MEMORY_READ: Self = Self(PalAccessFlags::MEMORY_READ);
    pub const MEMORY_WRITE: Self = Self(PalAccessFlags::MEMORY_WRITE);

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub(crate) const fn to_pal(self) -> PalAccessFlags {
        PalAccessFlags(self.0)
    }
}

/// タイムスタンプ記録ステージです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TimestampStage {
    TopOfPipe,
    ComputeShader,
    AllTransfer,
    BottomOfPipe,
}

impl TimestampStage {
    pub(crate) const fn to_pal(self) -> PalTimestampStage {
        match self {
            Self::TopOfPipe => PalTimestampStage::TopOfPipe,
            Self::ComputeShader => PalTimestampStage::ComputeShader,
            Self::AllTransfer => PalTimestampStage::AllTransfer,
            Self::BottomOfPipe => PalTimestampStage::BottomOfPipe,
        }
    }
}
