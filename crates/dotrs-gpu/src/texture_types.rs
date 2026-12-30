use dotrs_gpu_pal::{
    PalAddressMode, PalFilter, PalFormat, PalImageAspect, PalImageDesc, PalImageDimension,
    PalImageLayout, PalImageUsage, PalImageViewDimension, PalSamplerDesc,
};

use crate::handle::TextureId;
use crate::render_types::CompareFunction;
pub use crate::texture::{BufferTextureCopyRegion, TextureBarrier, TextureCopyRegion};

/// テクスチャフォーマット（LDR/sRGB・CV・HDR・Depth/Stencil・BC 圧縮対応）です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureFormat {
    R8Unorm,
    Rg8Unorm,
    Rgba8Unorm,
    Rgba8UnormSrgb,
    Bgra8Unorm,
    Bgra8UnormSrgb,
    R16Unorm,
    Rg16Unorm,
    Rgba16Unorm,
    R16Float,
    Rg16Float,
    Rgba16Float,
    R11G11B10Float,
    R32Uint,
    Rg32Uint,
    Rgba32Uint,
    R32Sint,
    R32Float,
    Rg32Float,
    Rgba32Float,
    Depth16Unorm,
    Depth32Float,
    Depth24PlusStencil8,
    Depth32FloatStencil8,
    Bc1RgbaUnorm,
    Bc1RgbaUnormSrgb,
    Bc2RgbaUnorm,
    Bc3RgbaUnorm,
    Bc4RUnorm,
    Bc5RgUnorm,
    Bc6hRgbUfloat,
    Bc7RgbaUnorm,
    Bc7RgbaUnormSrgb,
}

impl TextureFormat {
    /// v0.1 互換エイリアス（`Rgba8UnormSrgb`）です。
    #[allow(non_upper_case_globals)]
    pub const Rgba8Srgb: Self = Self::Rgba8UnormSrgb;
    /// v0.1 互換エイリアス（`Bgra8UnormSrgb`）です。
    #[allow(non_upper_case_globals)]
    pub const Bgra8Srgb: Self = Self::Bgra8UnormSrgb;

    /// ブロック寸法 `(width, height)` を返します（非圧縮は `(1, 1)`、BC 系は `(4, 4)`）。
    pub const fn block_dimensions(self) -> (u32, u32) {
        if self.is_bc_compressed() {
            (4, 4)
        } else {
            (1, 1)
        }
    }

    /// 1 ブロック（非圧縮時は 1 テクセル）あたりのバイト数を返します。
    pub const fn bytes_per_block(self) -> u32 {
        match self {
            Self::R8Unorm => 1,
            Self::Rg8Unorm | Self::R16Unorm | Self::R16Float | Self::Depth16Unorm => 2,
            Self::Rgba8Unorm
            | Self::Rgba8UnormSrgb
            | Self::Bgra8Unorm
            | Self::Bgra8UnormSrgb
            | Self::Rg16Unorm
            | Self::Rg16Float
            | Self::R11G11B10Float
            | Self::R32Uint
            | Self::R32Sint
            | Self::R32Float
            | Self::Depth32Float
            | Self::Depth24PlusStencil8 => 4,
            Self::Rgba16Unorm
            | Self::Rgba16Float
            | Self::Rg32Uint
            | Self::Rg32Float
            | Self::Depth32FloatStencil8
            | Self::Bc1RgbaUnorm
            | Self::Bc1RgbaUnormSrgb
            | Self::Bc4RUnorm => 8,
            Self::Rgba32Uint
            | Self::Rgba32Float
            | Self::Bc2RgbaUnorm
            | Self::Bc3RgbaUnorm
            | Self::Bc5RgUnorm
            | Self::Bc6hRgbUfloat
            | Self::Bc7RgbaUnorm
            | Self::Bc7RgbaUnormSrgb => 16,
        }
    }

    /// BC1〜BC7 圧縮フォーマットかを返します。
    pub const fn is_bc_compressed(self) -> bool {
        matches!(
            self,
            Self::Bc1RgbaUnorm
                | Self::Bc1RgbaUnormSrgb
                | Self::Bc2RgbaUnorm
                | Self::Bc3RgbaUnorm
                | Self::Bc4RUnorm
                | Self::Bc5RgUnorm
                | Self::Bc6hRgbUfloat
                | Self::Bc7RgbaUnorm
                | Self::Bc7RgbaUnormSrgb
        )
    }

    /// Depth 成分を持つかを返します。
    pub const fn is_depth(self) -> bool {
        matches!(
            self,
            Self::Depth16Unorm
                | Self::Depth32Float
                | Self::Depth24PlusStencil8
                | Self::Depth32FloatStencil8
        )
    }

    /// Stencil 成分を持つかを返します。
    pub const fn is_stencil(self) -> bool {
        matches!(self, Self::Depth24PlusStencil8 | Self::Depth32FloatStencil8)
    }

    /// Depth または Stencil フォーマットかを返します。
    pub const fn is_depth_or_stencil(self) -> bool {
        self.is_depth() || self.is_stencil()
    }

    /// 整数フォーマットかを返します。
    pub const fn is_integer(self) -> bool {
        matches!(
            self,
            Self::R32Uint | Self::Rg32Uint | Self::Rgba32Uint | Self::R32Sint
        )
    }

    /// 符号付き整数フォーマットかを返します。
    pub const fn is_signed_integer(self) -> bool {
        matches!(self, Self::R32Sint)
    }

    /// sRGB エンコードフォーマットかを返します。
    pub const fn is_srgb(self) -> bool {
        matches!(
            self,
            Self::Rgba8UnormSrgb
                | Self::Bgra8UnormSrgb
                | Self::Bc1RgbaUnormSrgb
                | Self::Bc7RgbaUnormSrgb
        )
    }

    pub(crate) const fn to_pal(self) -> PalFormat {
        match self {
            Self::R8Unorm => PalFormat::R8Unorm,
            Self::Rg8Unorm => PalFormat::Rg8Unorm,
            Self::Rgba8Unorm => PalFormat::Rgba8Unorm,
            Self::Rgba8UnormSrgb => PalFormat::Rgba8UnormSrgb,
            Self::Bgra8Unorm => PalFormat::Bgra8Unorm,
            Self::Bgra8UnormSrgb => PalFormat::Bgra8UnormSrgb,
            Self::R16Unorm => PalFormat::R16Unorm,
            Self::Rg16Unorm => PalFormat::Rg16Unorm,
            Self::Rgba16Unorm => PalFormat::Rgba16Unorm,
            Self::R16Float => PalFormat::R16Float,
            Self::Rg16Float => PalFormat::Rg16Float,
            Self::Rgba16Float => PalFormat::Rgba16Float,
            Self::R11G11B10Float => PalFormat::R11G11B10Float,
            Self::R32Uint => PalFormat::R32Uint,
            Self::Rg32Uint => PalFormat::Rg32Uint,
            Self::Rgba32Uint => PalFormat::Rgba32Uint,
            Self::R32Sint => PalFormat::R32Sint,
            Self::R32Float => PalFormat::R32Float,
            Self::Rg32Float => PalFormat::Rg32Float,
            Self::Rgba32Float => PalFormat::Rgba32Float,
            Self::Depth16Unorm => PalFormat::Depth16Unorm,
            Self::Depth32Float => PalFormat::Depth32Float,
            Self::Depth24PlusStencil8 => PalFormat::Depth24PlusStencil8,
            Self::Depth32FloatStencil8 => PalFormat::Depth32FloatStencil8,
            Self::Bc1RgbaUnorm => PalFormat::Bc1RgbaUnorm,
            Self::Bc1RgbaUnormSrgb => PalFormat::Bc1RgbaUnormSrgb,
            Self::Bc2RgbaUnorm => PalFormat::Bc2RgbaUnorm,
            Self::Bc3RgbaUnorm => PalFormat::Bc3RgbaUnorm,
            Self::Bc4RUnorm => PalFormat::Bc4RUnorm,
            Self::Bc5RgUnorm => PalFormat::Bc5RgUnorm,
            Self::Bc6hRgbUfloat => PalFormat::Bc6hRgbUfloat,
            Self::Bc7RgbaUnorm => PalFormat::Bc7RgbaUnorm,
            Self::Bc7RgbaUnormSrgb => PalFormat::Bc7RgbaUnormSrgb,
        }
    }
}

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
    pub concurrent_queue_sharing: bool,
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
            concurrent_queue_sharing: false,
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
            concurrent_queue_sharing: false,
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
            concurrent_queue_sharing: false,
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
            concurrent_queue_sharing: false,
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
            concurrent_sharing: self.concurrent_queue_sharing,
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

/// ミップマップフィルタモード互換エイリアスです。
pub type MipmapMode = FilterMode;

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

/// サンプラーボーダーカラー指定です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BorderColor {
    TransparentBlack,
    OpaqueBlack,
    OpaqueWhite,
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
