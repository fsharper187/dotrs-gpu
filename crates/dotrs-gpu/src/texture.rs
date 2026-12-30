use dotrs_gpu_pal::{
    PalAccessFlags, PalAddressMode, PalFilter, PalImageAspect, PalImageDesc, PalImageDimension,
    PalImageLayout, PalImageUsage, PalImageViewDimension, PalPipelineStage, PalSamplerDesc,
};

use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::TextureId;
use crate::render_types::{CompareFunction, TextureFormat};
use crate::types::{AccessFlags, PipelineStage};

/// テクスチャ次元です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureDimension {
    D2,
    D2Array,
    Cube,
    D3,
}

impl TextureDimension {
    pub(crate) const fn to_pal(self) -> PalImageDimension {
        match self {
            Self::D2 => PalImageDimension::D2,
            Self::D2Array => PalImageDimension::D2Array,
            Self::Cube => PalImageDimension::Cube,
            Self::D3 => PalImageDimension::D3,
        }
    }
}

/// テクスチャビュー次元です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureViewDimension {
    D2,
    D2Array,
    Cube,
    CubeArray,
    D3,
}

impl TextureViewDimension {
    pub(crate) const fn to_pal(self) -> PalImageViewDimension {
        match self {
            Self::D2 => PalImageViewDimension::D2,
            Self::D2Array => PalImageViewDimension::D2Array,
            Self::Cube => PalImageViewDimension::Cube,
            Self::CubeArray => PalImageViewDimension::CubeArray,
            Self::D3 => PalImageViewDimension::D3,
        }
    }
}

/// テクスチャアスペクト指定です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureAspect {
    Auto,
    Color,
    Depth,
    Stencil,
    DepthStencil,
}

impl TextureAspect {
    /// フォーマットから実効 `PalImageAspect` を導出します。
    pub const fn resolve_for_format(self, fmt: TextureFormat) -> PalImageAspect {
        match self {
            Self::Auto => {
                if fmt.is_depth() && fmt.is_stencil() {
                    PalImageAspect(PalImageAspect::DEPTH | PalImageAspect::STENCIL)
                } else if fmt.is_depth() {
                    PalImageAspect(PalImageAspect::DEPTH)
                } else if fmt.is_stencil() {
                    PalImageAspect(PalImageAspect::STENCIL)
                } else {
                    PalImageAspect(PalImageAspect::COLOR)
                }
            }
            Self::Color => PalImageAspect(PalImageAspect::COLOR),
            Self::Depth => PalImageAspect(PalImageAspect::DEPTH),
            Self::Stencil => PalImageAspect(PalImageAspect::STENCIL),
            Self::DepthStencil => PalImageAspect(PalImageAspect::DEPTH | PalImageAspect::STENCIL),
        }
    }
}

/// テクスチャ用途ビットフラグです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct TextureUsage(pub u32);

impl TextureUsage {
    pub const COPY_SRC: Self = Self(0x01);
    pub const COPY_DST: Self = Self(0x02);
    pub const TEXTURE_BINDING: Self = Self(0x04);
    pub const STORAGE_BINDING: Self = Self(0x08);
    pub const RENDER_ATTACHMENT: Self = Self(0x10);

    /// 用途フラグを結合します。
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// 指定フラグが含まれているかを返します。
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub(crate) const fn to_pal(self, fmt: TextureFormat) -> PalImageUsage {
        let mut out = 0u32;
        if self.contains(Self::COPY_SRC) {
            out |= PalImageUsage::TRANSFER_SRC;
        }
        if self.contains(Self::COPY_DST) {
            out |= PalImageUsage::TRANSFER_DST;
        }
        if self.contains(Self::TEXTURE_BINDING) {
            out |= PalImageUsage::SAMPLED;
        }
        if self.contains(Self::STORAGE_BINDING) {
            out |= PalImageUsage::STORAGE;
        }
        if self.contains(Self::RENDER_ATTACHMENT) {
            if fmt.is_depth_or_stencil() {
                out |= PalImageUsage::DEPTH_STENCIL_ATTACHMENT;
            } else {
                out |= PalImageUsage::COLOR_ATTACHMENT;
            }
        }
        PalImageUsage(out)
    }
}

/// テクスチャレイアウト状態です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureLayout {
    Undefined,
    General,
    ColorAttachment,
    DepthStencilAttachment,
    DepthStencilReadOnly,
    ShaderReadOnly,
    TransferSrc,
    TransferDst,
    PresentSrc,
}

impl TextureLayout {
    pub(crate) const fn to_pal(self) -> PalImageLayout {
        match self {
            Self::Undefined => PalImageLayout::Undefined,
            Self::General => PalImageLayout::General,
            Self::ColorAttachment => PalImageLayout::ColorAttachment,
            Self::DepthStencilAttachment => PalImageLayout::DepthStencilAttachment,
            Self::DepthStencilReadOnly => PalImageLayout::DepthStencilReadOnly,
            Self::ShaderReadOnly => PalImageLayout::ShaderReadOnly,
            Self::TransferSrc => PalImageLayout::TransferSrc,
            Self::TransferDst => PalImageLayout::TransferDst,
            Self::PresentSrc => PalImageLayout::PresentSrc,
        }
    }
}

/// テクスチャ生成記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureDescriptor {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_level_count: u32,
    pub array_layer_count: u32,
    pub dimension: TextureDimension,
    pub format: TextureFormat,
    pub usage: TextureUsage,
    pub dedicated: bool,
}

impl TextureDescriptor {
    /// 標準 2D テクスチャ記述子を生成します。
    pub const fn new_2d(
        width: u32,
        height: u32,
        format: TextureFormat,
        usage: TextureUsage,
    ) -> Self {
        Self {
            width,
            height,
            depth: 1,
            mip_level_count: 1,
            array_layer_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage,
            dedicated: false,
        }
    }

    /// 2D 配列テクスチャ記述子を生成します。
    pub const fn new_2d_array(
        width: u32,
        height: u32,
        layers: u32,
        format: TextureFormat,
        usage: TextureUsage,
    ) -> Self {
        Self {
            width,
            height,
            depth: 1,
            mip_level_count: 1,
            array_layer_count: layers,
            dimension: TextureDimension::D2Array,
            format,
            usage,
            dedicated: false,
        }
    }

    /// Cube テクスチャ記述子を生成します（`size × size` × 6 面）。
    pub const fn new_cube(size: u32, format: TextureFormat, usage: TextureUsage) -> Self {
        Self {
            width: size,
            height: size,
            depth: 1,
            mip_level_count: 1,
            array_layer_count: 6,
            dimension: TextureDimension::Cube,
            format,
            usage,
            dedicated: false,
        }
    }

    /// 3D テクスチャ記述子を生成します。
    pub const fn new_3d(
        width: u32,
        height: u32,
        depth: u32,
        format: TextureFormat,
        usage: TextureUsage,
    ) -> Self {
        Self {
            width,
            height,
            depth,
            mip_level_count: 1,
            array_layer_count: 1,
            dimension: TextureDimension::D3,
            format,
            usage,
            dedicated: false,
        }
    }

    /// Mip レベル数を指定します。
    pub const fn with_mip_level_count(mut self, mips: u32) -> Self {
        self.mip_level_count = mips;
        self
    }

    /// 配列レイヤ数を指定します。
    pub const fn with_array_layer_count(mut self, layers: u32) -> Self {
        self.array_layer_count = layers;
        self
    }

    /// テクスチャ次元に応じた既定ビュー次元を返します。
    pub const fn default_view_dimension(self) -> TextureViewDimension {
        match self.dimension {
            TextureDimension::D2 => TextureViewDimension::D2,
            TextureDimension::D2Array => TextureViewDimension::D2Array,
            TextureDimension::Cube => TextureViewDimension::Cube,
            TextureDimension::D3 => TextureViewDimension::D3,
        }
    }

    /// 指定 Mip レベルの論理寸法 `(width, height, depth)` を返します。
    pub const fn mip_extent(self, mip_level: u32) -> (u32, u32, u32) {
        let shift = if mip_level >= 31 { 31 } else { mip_level };
        let w = self.width >> shift;
        let h = self.height >> shift;
        let d = match self.dimension {
            TextureDimension::D3 => self.depth >> shift,
            _ => 1,
        };
        (
            if w == 0 { 1 } else { w },
            if h == 0 { 1 } else { h },
            if d == 0 { 1 } else { d },
        )
    }

    pub(crate) const fn to_pal(self) -> PalImageDesc {
        PalImageDesc {
            width: self.width,
            height: self.height,
            depth: self.depth,
            mip_levels: self.mip_level_count,
            array_layers: self.array_layer_count,
            dimension: self.dimension.to_pal(),
            format: self.format.to_pal(),
            usage: self.usage.to_pal(self.format),
        }
    }
}

/// テクスチャビュー生成記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureViewDescriptor {
    pub texture: TextureId,
    pub format: Option<TextureFormat>,
    pub dimension: Option<TextureViewDimension>,
    pub aspect: TextureAspect,
    pub base_mip_level: u32,
    pub mip_level_count: Option<u32>,
    pub base_array_layer: u32,
    pub array_layer_count: Option<u32>,
}

impl TextureViewDescriptor {
    /// 全範囲の既定ビュー記述子を作成します。
    pub const fn new(texture: TextureId) -> Self {
        Self {
            texture,
            format: None,
            dimension: None,
            aspect: TextureAspect::Auto,
            base_mip_level: 0,
            mip_level_count: None,
            base_array_layer: 0,
            array_layer_count: None,
        }
    }

    /// ビュー次元を指定します。
    pub const fn with_dimension(mut self, dim: TextureViewDimension) -> Self {
        self.dimension = Some(dim);
        self
    }

    /// アスペクトを指定します。
    pub const fn with_aspect(mut self, aspect: TextureAspect) -> Self {
        self.aspect = aspect;
        self
    }

    /// Mip 範囲を指定します。
    pub const fn with_mip_range(mut self, base: u32, count: u32) -> Self {
        self.base_mip_level = base;
        self.mip_level_count = Some(count);
        self
    }

    /// 配列レイヤ範囲を指定します。
    pub const fn with_array_range(mut self, base: u32, count: u32) -> Self {
        self.base_array_layer = base;
        self.array_layer_count = Some(count);
        self
    }
}

/// サンプラーフィルタモードです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FilterMode {
    Nearest,
    Linear,
}

impl FilterMode {
    const fn to_pal(self) -> PalFilter {
        match self {
            Self::Nearest => PalFilter::Nearest,
            Self::Linear => PalFilter::Linear,
        }
    }
}

/// サンプラーアドレスモードです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AddressMode {
    ClampToEdge,
    Repeat,
    MirrorRepeat,
}

impl AddressMode {
    const fn to_pal(self) -> PalAddressMode {
        match self {
            Self::ClampToEdge => PalAddressMode::ClampToEdge,
            Self::Repeat => PalAddressMode::Repeat,
            Self::MirrorRepeat => PalAddressMode::MirrorRepeat,
        }
    }
}

/// サンプラー生成記述子です。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerDescriptor {
    pub mag_filter: FilterMode,
    pub min_filter: FilterMode,
    pub mipmap_filter: FilterMode,
    pub address_mode_u: AddressMode,
    pub address_mode_v: AddressMode,
    pub address_mode_w: AddressMode,
    pub lod_min_clamp: f32,
    pub lod_max_clamp: f32,
    pub compare: Option<CompareFunction>,
    pub max_anisotropy: u16,
}

impl SamplerDescriptor {
    /// Nearest / ClampToEdge の既定サンプラー記述子を生成します。
    pub const fn new_nearest() -> Self {
        Self {
            mag_filter: FilterMode::Nearest,
            min_filter: FilterMode::Nearest,
            mipmap_filter: FilterMode::Nearest,
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::ClampToEdge,
            lod_min_clamp: 0.0,
            lod_max_clamp: 16.0,
            compare: None,
            max_anisotropy: 1,
        }
    }

    /// Linear / ClampToEdge の既定サンプラー記述子を生成します。
    pub const fn new_linear() -> Self {
        Self {
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Linear,
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::ClampToEdge,
            lod_min_clamp: 0.0,
            lod_max_clamp: 16.0,
            compare: None,
            max_anisotropy: 1,
        }
    }

    /// U/V/W 共通アドレスモードを指定します。
    pub const fn with_address_mode(mut self, mode: AddressMode) -> Self {
        self.address_mode_u = mode;
        self.address_mode_v = mode;
        self.address_mode_w = mode;
        self
    }

    /// LOD クランプ範囲を指定します。
    pub const fn with_lod_clamp(mut self, min_lod: f32, max_lod: f32) -> Self {
        self.lod_min_clamp = min_lod;
        self.lod_max_clamp = max_lod;
        self
    }

    /// 異方性フィルタ上限を指定します。
    pub const fn with_max_anisotropy(mut self, aniso: u16) -> Self {
        self.max_anisotropy = aniso;
        self
    }

    pub(crate) const fn to_pal(self) -> PalSamplerDesc {
        PalSamplerDesc {
            mag_filter: self.mag_filter.to_pal(),
            min_filter: self.min_filter.to_pal(),
            mipmap_filter: self.mipmap_filter.to_pal(),
            address_mode_u: self.address_mode_u.to_pal(),
            address_mode_v: self.address_mode_v.to_pal(),
            address_mode_w: self.address_mode_w.to_pal(),
            lod_min_bits: self.lod_min_clamp.to_bits(),
            lod_max_bits: self.lod_max_clamp.to_bits(),
            compare: match self.compare {
                Some(c) => Some(c.to_pal()),
                None => None,
            },
            max_anisotropy: self.max_anisotropy,
        }
    }
}

/// テクスチャ明示レイアウト遷移バリア記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureBarrier {
    pub texture: TextureId,
    pub old_layout: TextureLayout,
    pub new_layout: TextureLayout,
    pub base_mip_level: u32,
    pub mip_level_count: Option<u32>,
    pub base_array_layer: u32,
    pub array_layer_count: Option<u32>,
}

impl TextureBarrier {
    /// 全サブリソース対象のレイアウト遷移バリアを作成します。
    pub const fn new(
        texture: TextureId,
        old_layout: TextureLayout,
        new_layout: TextureLayout,
    ) -> Self {
        Self {
            texture,
            old_layout,
            new_layout,
            base_mip_level: 0,
            mip_level_count: None,
            base_array_layer: 0,
            array_layer_count: None,
        }
    }

    /// 対象 Mip 範囲を指定します。
    pub const fn with_mip_range(mut self, base: u32, count: u32) -> Self {
        self.base_mip_level = base;
        self.mip_level_count = Some(count);
        self
    }

    /// 対象配列レイヤ範囲を指定します。
    pub const fn with_array_range(mut self, base: u32, count: u32) -> Self {
        self.base_array_layer = base;
        self.array_layer_count = Some(count);
        self
    }
}

/// Buffer ⇄ Texture 部分矩形・行ストライド付きコピー領域記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferTextureCopyRegion {
    pub buffer_offset: u64,
    pub bytes_per_row: u32,
    pub rows_per_image: u32,
    pub mip_level: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
    pub texture_offset: (u32, u32, u32),
    pub texture_extent: (u32, u32, u32),
    pub aspect: TextureAspect,
}

impl BufferTextureCopyRegion {
    /// 単一 2D 密充填領域コピーを作成します。
    pub const fn new_2d(width: u32, height: u32) -> Self {
        Self {
            buffer_offset: 0,
            bytes_per_row: 0,
            rows_per_image: 0,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
            texture_offset: (0, 0, 0),
            texture_extent: (width, height, 1),
            aspect: TextureAspect::Auto,
        }
    }
}

/// Texture ⇄ Texture コピー領域記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureCopyRegion {
    pub src_mip_level: u32,
    pub src_base_array_layer: u32,
    pub src_offset: (u32, u32, u32),
    pub dst_mip_level: u32,
    pub dst_base_array_layer: u32,
    pub dst_offset: (u32, u32, u32),
    pub layer_count: u32,
    pub extent: (u32, u32, u32),
    pub aspect: TextureAspect,
}

/// レイアウトに応じた `(PipelineStage, AccessFlags)` を安全に自動導出します。
pub(crate) fn layout_stage_access(
    layout: TextureLayout,
    is_src: bool,
) -> (PipelineStage, AccessFlags) {
    match layout {
        TextureLayout::Undefined => (
            if is_src {
                PipelineStage(PalPipelineStage::TOP_OF_PIPE)
            } else {
                PipelineStage(PalPipelineStage::BOTTOM_OF_PIPE)
            },
            AccessFlags(PalAccessFlags::NONE),
        ),
        TextureLayout::General => (
            PipelineStage(PalPipelineStage::COMPUTE_SHADER | PalPipelineStage::FRAGMENT_SHADER),
            AccessFlags(PalAccessFlags::SHADER_READ | PalAccessFlags::SHADER_WRITE),
        ),
        TextureLayout::ColorAttachment => (
            PipelineStage(PalPipelineStage::COLOR_ATTACHMENT_OUTPUT),
            AccessFlags(
                PalAccessFlags::COLOR_ATTACHMENT_READ | PalAccessFlags::COLOR_ATTACHMENT_WRITE,
            ),
        ),
        TextureLayout::DepthStencilAttachment => (
            PipelineStage(
                PalPipelineStage::EARLY_FRAGMENT_TESTS | PalPipelineStage::LATE_FRAGMENT_TESTS,
            ),
            AccessFlags(
                PalAccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | PalAccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            ),
        ),
        TextureLayout::DepthStencilReadOnly => (
            PipelineStage(
                PalPipelineStage::EARLY_FRAGMENT_TESTS
                    | PalPipelineStage::LATE_FRAGMENT_TESTS
                    | PalPipelineStage::FRAGMENT_SHADER,
            ),
            AccessFlags(
                PalAccessFlags::DEPTH_STENCIL_ATTACHMENT_READ | PalAccessFlags::SHADER_READ,
            ),
        ),
        TextureLayout::ShaderReadOnly => (
            PipelineStage(
                PalPipelineStage::VERTEX_SHADER
                    | PalPipelineStage::FRAGMENT_SHADER
                    | PalPipelineStage::COMPUTE_SHADER,
            ),
            AccessFlags(PalAccessFlags::SHADER_READ),
        ),
        TextureLayout::TransferSrc => (
            PipelineStage(PalPipelineStage::ALL_TRANSFER),
            AccessFlags(PalAccessFlags::TRANSFER_READ),
        ),
        TextureLayout::TransferDst => (
            PipelineStage(PalPipelineStage::ALL_TRANSFER),
            AccessFlags(PalAccessFlags::TRANSFER_WRITE),
        ),
        TextureLayout::PresentSrc => (
            PipelineStage(PalPipelineStage::BOTTOM_OF_PIPE),
            AccessFlags(PalAccessFlags::NONE),
        ),
    }
}

/// `BufferTextureCopyRegion` の境界・整列・行ストライドを検証し、
/// `(buffer_row_length_texels, buffer_image_height_texels, required_end_bytes)` を返します。
pub(crate) fn validate_buffer_texture_copy(
    tex: TextureDescriptor,
    buf_size: u64,
    region: &BufferTextureCopyRegion,
) -> GpuResult<(u32, u32, u64)> {
    let fmt = tex.format;
    let (bw, bh) = fmt.block_dimensions();
    let bpb = fmt.bytes_per_block() as u64;
    if region.buffer_offset % 4 != 0 || region.buffer_offset % bpb != 0 {
        return Err(GpuError::new(
            GpuErrorKind::InvalidDescriptor,
            "buffer_offset は 4 バイトおよびフォーマットブロックバイト数の倍数である必要があります",
        ));
    }
    if region.mip_level >= tex.mip_level_count {
        return Err(GpuError::new(
            GpuErrorKind::OutOfBounds,
            "mip_level がテクスチャ範囲外です",
        ));
    }
    let layer_end = region
        .base_array_layer
        .checked_add(region.layer_count)
        .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfBounds, "array layer 範囲が溢れました"))?;
    if region.layer_count == 0 || layer_end > tex.array_layer_count {
        return Err(GpuError::new(
            GpuErrorKind::OutOfBounds,
            "array layer 範囲がテクスチャ範囲外です",
        ));
    }
    let (mw, mh, md) = tex.mip_extent(region.mip_level);
    let (ox, oy, oz) = region.texture_offset;
    let (ew, eh, ed) = region.texture_extent;
    if ew == 0 || eh == 0 || ed == 0 {
        return Err(GpuError::new(
            GpuErrorKind::InvalidDescriptor,
            "texture_extent の各次元は 1 以上である必要があります",
        ));
    }
    let ex = ox
        .checked_add(ew)
        .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfBounds, "X 範囲が溢れました"))?;
    let ey = oy
        .checked_add(eh)
        .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfBounds, "Y 範囲が溢れました"))?;
    let ez = oz
        .checked_add(ed)
        .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfBounds, "Z 範囲が溢れました"))?;
    if ex > mw || ey > mh || ez > md {
        return Err(GpuError::new(
            GpuErrorKind::OutOfBounds,
            "texture_extent が対象 Mip レベルの寸法を超過しています",
        ));
    }

    let blocks_x = ew.div_ceil(bw) as u64;
    let blocks_y = eh.div_ceil(bh) as u64;
    let tight_row_bytes = blocks_x
        .checked_mul(bpb)
        .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfBounds, "行バイト数が溢れました"))?;

    let (row_len_texels, row_stride_bytes) = if region.bytes_per_row == 0 {
        (0u32, tight_row_bytes)
    } else {
        let bpr = region.bytes_per_row as u64;
        if bpr % bpb != 0 || bpr < tight_row_bytes {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "bytes_per_row はブロックバイト数の整数倍かつコピー幅バイト数以上である必要があります",
            ));
        }
        let blocks_per_row = bpr / bpb;
        let texels_per_row =
            u32::try_from(blocks_per_row.checked_mul(bw as u64).ok_or_else(|| {
                GpuError::new(GpuErrorKind::OutOfBounds, "row_length が溢れました")
            })?)
            .map_err(|_| GpuError::new(GpuErrorKind::OutOfBounds, "row_length が u32 超過です"))?;
        (texels_per_row, bpr)
    };

    let (img_h_texels, slice_rows) = if region.rows_per_image == 0 {
        (0u32, blocks_y)
    } else {
        if region.rows_per_image < eh {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "rows_per_image はコピー高さ以上である必要があります",
            ));
        }
        (
            region.rows_per_image,
            region.rows_per_image.div_ceil(bh) as u64,
        )
    };

    let total_slices = (ed as u64)
        .checked_mul(region.layer_count as u64)
        .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfBounds, "スライス総数が溢れました"))?;
    let last_slice_bytes = blocks_y
        .saturating_sub(1)
        .checked_mul(row_stride_bytes)
        .and_then(|v| v.checked_add(tight_row_bytes))
        .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfBounds, "最終スライス長が溢れました"))?;
    let slice_stride = slice_rows.checked_mul(row_stride_bytes).ok_or_else(|| {
        GpuError::new(GpuErrorKind::OutOfBounds, "スライスストライドが溢れました")
    })?;
    let total_bytes = total_slices
        .saturating_sub(1)
        .checked_mul(slice_stride)
        .and_then(|v| v.checked_add(last_slice_bytes))
        .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfBounds, "必要バッファ長が溢れました"))?;
    let end = region
        .buffer_offset
        .checked_add(total_bytes)
        .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfBounds, "バッファ終端計算が溢れました"))?;
    if end > buf_size {
        return Err(GpuError::new(
            GpuErrorKind::OutOfBounds,
            "BufferTextureCopyRegion がバッファサイズを超過しています",
        ));
    }
    Ok((row_len_texels, img_h_texels, end))
}
