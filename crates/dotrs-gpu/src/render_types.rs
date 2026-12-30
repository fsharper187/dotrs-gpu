use dotrs_gpu_pal::{
    PalBlendComponent, PalBlendFactor, PalBlendOp, PalBlendState, PalColorTargetState,
    PalCompareOp, PalFormat, PalLoadOp, PalRect2D, PalStoreOp, PalViewport,
};

use crate::handle::TextureViewId;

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

/// アタッチメントロード操作です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LoadOp {
    Load,
    Clear,
    DontCare,
}

impl LoadOp {
    pub(crate) const fn to_pal(self) -> PalLoadOp {
        match self {
            Self::Load => PalLoadOp::Load,
            Self::Clear => PalLoadOp::Clear,
            Self::DontCare => PalLoadOp::DontCare,
        }
    }
}

/// アタッチメントストア操作です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StoreOp {
    Store,
    DontCare,
}

impl StoreOp {
    pub(crate) const fn to_pal(self) -> PalStoreOp {
        match self {
            Self::Store => PalStoreOp::Store,
            Self::DontCare => PalStoreOp::DontCare,
        }
    }
}

/// Dynamic Rendering（MRT）用カラーアタッチメント記述子です。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorAttachment {
    pub view: TextureViewId,
    pub load_op: LoadOp,
    pub store_op: StoreOp,
    pub clear_color: [f32; 4],
}

impl ColorAttachment {
    /// クリア付きカラーアタッチメントを生成します。
    pub const fn clear(view: TextureViewId, clear_color: [f32; 4]) -> Self {
        Self {
            view,
            load_op: LoadOp::Clear,
            store_op: StoreOp::Store,
            clear_color,
        }
    }

    /// 既存内容を保持するカラーアタッチメントを生成します。
    pub const fn load(view: TextureViewId) -> Self {
        Self {
            view,
            load_op: LoadOp::Load,
            store_op: StoreOp::Store,
            clear_color: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Dynamic Rendering Depth / Stencil アタッチメント記述子です。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthStencilAttachment {
    pub view: TextureViewId,
    pub depth_load_op: LoadOp,
    pub depth_store_op: StoreOp,
    pub depth_clear_value: f32,
    pub stencil_load_op: LoadOp,
    pub stencil_store_op: StoreOp,
    pub stencil_clear_value: u32,
    pub read_only: bool,
}

impl DepthStencilAttachment {
    /// クリア＋書き込み有効の Depth アタッチメントを生成します。
    pub const fn clear_depth(view: TextureViewId, clear_value: f32) -> Self {
        Self {
            view,
            depth_load_op: LoadOp::Clear,
            depth_store_op: StoreOp::Store,
            depth_clear_value: clear_value,
            stencil_load_op: LoadOp::DontCare,
            stencil_store_op: StoreOp::DontCare,
            stencil_clear_value: 0,
            read_only: false,
        }
    }

    /// 既存 Depth を読み取るアタッチメントを生成します（Early-Z 第 2 パス等）。
    pub const fn load_depth(view: TextureViewId, read_only: bool) -> Self {
        Self {
            view,
            depth_load_op: LoadOp::Load,
            depth_store_op: if read_only {
                StoreOp::DontCare
            } else {
                StoreOp::Store
            },
            depth_clear_value: 1.0,
            stencil_load_op: LoadOp::DontCare,
            stencil_store_op: StoreOp::DontCare,
            stencil_clear_value: 0,
            read_only,
        }
    }
}

/// 2D レンダー領域記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct RenderArea {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl RenderArea {
    /// 原点 `(0, 0)` から指定サイズのレンダー領域を作成します。
    pub const fn new(width: u32, height: u32) -> Self {
        Self {
            x: 0,
            y: 0,
            width,
            height,
        }
    }

    pub(crate) const fn to_pal(self) -> PalRect2D {
        PalRect2D {
            x: self.x,
            y: self.y,
            width: self.width,
            height: self.height,
        }
    }
}

/// Scissor 矩形記述子です。
pub type ScissorRect = RenderArea;

/// Viewport 記述子です。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

impl Viewport {
    /// 標準深度範囲 `[0.0, 1.0]` の Viewport を作成します。
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
            min_depth: 0.0,
            max_depth: 1.0,
        }
    }

    pub(crate) const fn to_pal(self) -> PalViewport {
        PalViewport {
            x_bits: self.x.to_bits(),
            y_bits: self.y.to_bits(),
            width_bits: self.width.to_bits(),
            height_bits: self.height.to_bits(),
            min_depth_bits: self.min_depth.to_bits(),
            max_depth_bits: self.max_depth.to_bits(),
        }
    }
}

/// Dynamic Rendering パス記述子です。
#[derive(Clone, Copy, Debug)]
pub struct RenderPassDescriptor<'a> {
    pub color_attachments: &'a [ColorAttachment],
    pub depth_stencil_attachment: Option<DepthStencilAttachment>,
    pub render_area: RenderArea,
}

/// インデックスバッファ型です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexFormat {
    Uint16,
    Uint32,
}

/// ブレンド係数（GUI Dual-Source Blending 対応）です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlendFactor {
    Zero,
    One,
    Src,
    OneMinusSrc,
    Dst,
    OneMinusDst,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstAlpha,
    OneMinusDstAlpha,
    Constant,
    OneMinusConstant,
    SrcAlphaSaturate,
    Src1,
    OneMinusSrc1,
    Src1Alpha,
    OneMinusSrc1Alpha,
}

impl BlendFactor {
    #[allow(non_upper_case_globals)]
    pub const SrcColor: Self = Self::Src;
    #[allow(non_upper_case_globals)]
    pub const OneMinusSrcColor: Self = Self::OneMinusSrc;
    #[allow(non_upper_case_globals)]
    pub const DstColor: Self = Self::Dst;
    #[allow(non_upper_case_globals)]
    pub const OneMinusDstColor: Self = Self::OneMinusDst;
    #[allow(non_upper_case_globals)]
    pub const Src1Color: Self = Self::Src1;
    #[allow(non_upper_case_globals)]
    pub const OneMinusSrc1Color: Self = Self::OneMinusSrc1;

    /// Dual-Source Blending 専用係数かを返します。
    pub const fn is_dual_source(self) -> bool {
        matches!(
            self,
            Self::Src1 | Self::OneMinusSrc1 | Self::Src1Alpha | Self::OneMinusSrc1Alpha
        )
    }

    pub(crate) const fn to_pal(self) -> PalBlendFactor {
        match self {
            Self::Zero => PalBlendFactor::Zero,
            Self::One => PalBlendFactor::One,
            Self::Src => PalBlendFactor::Src,
            Self::OneMinusSrc => PalBlendFactor::OneMinusSrc,
            Self::Dst => PalBlendFactor::Dst,
            Self::OneMinusDst => PalBlendFactor::OneMinusDst,
            Self::SrcAlpha => PalBlendFactor::SrcAlpha,
            Self::OneMinusSrcAlpha => PalBlendFactor::OneMinusSrcAlpha,
            Self::DstAlpha => PalBlendFactor::DstAlpha,
            Self::OneMinusDstAlpha => PalBlendFactor::OneMinusDstAlpha,
            Self::Constant => PalBlendFactor::Constant,
            Self::OneMinusConstant => PalBlendFactor::OneMinusConstant,
            Self::SrcAlphaSaturate => PalBlendFactor::SrcAlphaSaturate,
            Self::Src1 => PalBlendFactor::Src1,
            Self::OneMinusSrc1 => PalBlendFactor::OneMinusSrc1,
            Self::Src1Alpha => PalBlendFactor::Src1Alpha,
            Self::OneMinusSrc1Alpha => PalBlendFactor::OneMinusSrc1Alpha,
        }
    }
}

/// ブレンド演算です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlendOperation {
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
}

impl BlendOperation {
    pub(crate) const fn to_pal(self) -> PalBlendOp {
        match self {
            Self::Add => PalBlendOp::Add,
            Self::Subtract => PalBlendOp::Subtract,
            Self::ReverseSubtract => PalBlendOp::ReverseSubtract,
            Self::Min => PalBlendOp::Min,
            Self::Max => PalBlendOp::Max,
        }
    }
}

/// 単一成分（Color または Alpha）のブレンド式です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlendComponent {
    pub src_factor: BlendFactor,
    pub dst_factor: BlendFactor,
    pub operation: BlendOperation,
}

impl BlendComponent {
    pub const REPLACE: Self = Self {
        src_factor: BlendFactor::One,
        dst_factor: BlendFactor::Zero,
        operation: BlendOperation::Add,
    };

    pub const OVER: Self = Self {
        src_factor: BlendFactor::SrcAlpha,
        dst_factor: BlendFactor::OneMinusSrcAlpha,
        operation: BlendOperation::Add,
    };

    pub(crate) const fn to_pal(self) -> PalBlendComponent {
        PalBlendComponent {
            src_factor: self.src_factor.to_pal(),
            dst_factor: self.dst_factor.to_pal(),
            operation: self.operation.to_pal(),
        }
    }

    pub(crate) const fn uses_dual_source(self) -> bool {
        self.src_factor.is_dual_source() || self.dst_factor.is_dual_source()
    }
}

/// ブレンドステートです。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlendState {
    pub color: BlendComponent,
    pub alpha: BlendComponent,
}

impl BlendState {
    pub const REPLACE: Self = Self {
        color: BlendComponent::REPLACE,
        alpha: BlendComponent::REPLACE,
    };

    pub const ALPHA_BLENDING: Self = Self {
        color: BlendComponent::OVER,
        alpha: BlendComponent {
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::OneMinusSrcAlpha,
            operation: BlendOperation::Add,
        },
    };

    /// Dual-Source サブピクセルブレンド用ステートです。
    pub const DUAL_SOURCE_OVER: Self = Self {
        color: BlendComponent {
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::OneMinusSrc1,
            operation: BlendOperation::Add,
        },
        alpha: BlendComponent {
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::OneMinusSrc1Alpha,
            operation: BlendOperation::Add,
        },
    };

    pub(crate) const fn to_pal(self) -> PalBlendState {
        PalBlendState {
            color: self.color.to_pal(),
            alpha: self.alpha.to_pal(),
        }
    }

    pub(crate) const fn uses_dual_source(self) -> bool {
        self.color.uses_dual_source() || self.alpha.uses_dual_source()
    }
}

/// カラー書き込みマスクです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColorWriteMask(pub u32);

impl ColorWriteMask {
    pub const R: Self = Self(0x01);
    pub const G: Self = Self(0x02);
    pub const B: Self = Self(0x04);
    pub const A: Self = Self(0x08);
    pub const ALL: Self = Self(0x0F);

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// カラー出力ターゲット記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorTargetState {
    pub format: TextureFormat,
    pub blend: Option<BlendState>,
    pub write_mask: ColorWriteMask,
}

impl ColorTargetState {
    /// ブレンド無効・全チャンネル書き込みのターゲットを生成します。
    pub const fn replace(format: TextureFormat) -> Self {
        Self {
            format,
            blend: None,
            write_mask: ColorWriteMask::ALL,
        }
    }

    pub(crate) const fn to_pal(self) -> PalColorTargetState {
        PalColorTargetState {
            format: self.format.to_pal(),
            blend: match self.blend {
                Some(b) => Some(b.to_pal()),
                None => None,
            },
            write_mask: self.write_mask.0,
        }
    }
}

/// 深度・ステンシル・サンプラー比較関数です（Reverse-Z 用 `Greater` / `GreaterEqual` 含む）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompareFunction {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

impl CompareFunction {
    #[allow(non_upper_case_globals)]
    pub const LessOrEqual: Self = Self::LessEqual;
    #[allow(non_upper_case_globals)]
    pub const GreaterOrEqual: Self = Self::GreaterEqual;

    pub(crate) const fn to_pal(self) -> PalCompareOp {
        match self {
            Self::Never => PalCompareOp::Never,
            Self::Less => PalCompareOp::Less,
            Self::Equal => PalCompareOp::Equal,
            Self::LessEqual => PalCompareOp::LessEqual,
            Self::Greater => PalCompareOp::Greater,
            Self::NotEqual => PalCompareOp::NotEqual,
            Self::GreaterEqual => PalCompareOp::GreaterEqual,
            Self::Always => PalCompareOp::Always,
        }
    }
}

/// v0.1 互換エイリアスです。
pub type CompareOp = CompareFunction;

/// `draw_indirect` コマンド引数レイアウト（16 バイト）です。
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct DrawIndirectArgs {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
}

impl DrawIndirectArgs {
    /// バイト列へ変換します（`unsafe` 不要）。
    pub const fn to_le_bytes(&self) -> [u8; 16] {
        let [a0, a1, a2, a3] = self.vertex_count.to_le_bytes();
        let [b0, b1, b2, b3] = self.instance_count.to_le_bytes();
        let [c0, c1, c2, c3] = self.first_vertex.to_le_bytes();
        let [d0, d1, d2, d3] = self.first_instance.to_le_bytes();
        [
            a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3,
        ]
    }

    /// 16 バイト配列から復元します。
    pub const fn from_le_bytes(bytes: [u8; 16]) -> Self {
        let [
            a0,
            a1,
            a2,
            a3,
            b0,
            b1,
            b2,
            b3,
            c0,
            c1,
            c2,
            c3,
            d0,
            d1,
            d2,
            d3,
        ] = bytes;
        Self {
            vertex_count: u32::from_le_bytes([a0, a1, a2, a3]),
            instance_count: u32::from_le_bytes([b0, b1, b2, b3]),
            first_vertex: u32::from_le_bytes([c0, c1, c2, c3]),
            first_instance: u32::from_le_bytes([d0, d1, d2, d3]),
        }
    }

    /// 任意スライス先頭 16 バイトから復元します。
    pub fn try_from_slice(bytes: &[u8]) -> Option<Self> {
        let head = bytes.get(..16)?;
        let arr = <[u8; 16]>::try_from(head).ok()?;
        Some(Self::from_le_bytes(arr))
    }
}

/// `draw_indexed_indirect` コマンド引数レイアウト（20 バイト）です。
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct DrawIndexedIndirectArgs {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub vertex_offset: i32,
    pub first_instance: u32,
}

impl DrawIndexedIndirectArgs {
    /// バイト列へ変換します（`unsafe` 不要）。
    pub const fn to_le_bytes(&self) -> [u8; 20] {
        let [a0, a1, a2, a3] = self.index_count.to_le_bytes();
        let [b0, b1, b2, b3] = self.instance_count.to_le_bytes();
        let [c0, c1, c2, c3] = self.first_index.to_le_bytes();
        let [d0, d1, d2, d3] = self.vertex_offset.to_le_bytes();
        let [e0, e1, e2, e3] = self.first_instance.to_le_bytes();
        [
            a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3, e0, e1, e2, e3,
        ]
    }

    /// 20 バイト配列から復元します。
    pub const fn from_le_bytes(bytes: [u8; 20]) -> Self {
        let [
            a0,
            a1,
            a2,
            a3,
            b0,
            b1,
            b2,
            b3,
            c0,
            c1,
            c2,
            c3,
            d0,
            d1,
            d2,
            d3,
            e0,
            e1,
            e2,
            e3,
        ] = bytes;
        Self {
            index_count: u32::from_le_bytes([a0, a1, a2, a3]),
            instance_count: u32::from_le_bytes([b0, b1, b2, b3]),
            first_index: u32::from_le_bytes([c0, c1, c2, c3]),
            vertex_offset: i32::from_le_bytes([d0, d1, d2, d3]),
            first_instance: u32::from_le_bytes([e0, e1, e2, e3]),
        }
    }

    /// 任意スライス先頭 20 バイトから復元します。
    pub fn try_from_slice(bytes: &[u8]) -> Option<Self> {
        let head = bytes.get(..20)?;
        let arr = <[u8; 20]>::try_from(head).ok()?;
        Some(Self::from_le_bytes(arr))
    }
}

/// v0.1 互換エイリアスです。
pub type DrawIndirectCommand = DrawIndirectArgs;
/// v0.1 互換エイリアスです。
pub type DrawIndexedIndirectCommand = DrawIndexedIndirectArgs;
