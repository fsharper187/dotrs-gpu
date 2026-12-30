use alloc::string::String;
use alloc::vec::Vec;

use crate::types::PalDescriptorType;

/// テクスチャ／画像フォーマットです（LDR/sRGB・CV・HDR・Depth/Stencil・BC 圧縮対応）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalFormat {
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

/// 物理デバイスのフォーマット別機能サポート状況です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PalFormatFeatures {
    pub sampled_image: bool,
    pub storage_image: bool,
    pub color_attachment: bool,
    pub color_attachment_blend: bool,
    pub depth_stencil_attachment: bool,
    pub linear_filter: bool,
}

/// 画像リソースの次元です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalImageDimension {
    D2,
    D2Array,
    Cube,
    D3,
}

/// 画像ビューの次元です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalImageViewDimension {
    D2,
    D2Array,
    Cube,
    CubeArray,
    D3,
}

/// 画像用途ビットフラグです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct PalImageUsage(pub u32);

impl PalImageUsage {
    pub const TRANSFER_SRC: u32 = 0x01;
    pub const TRANSFER_DST: u32 = 0x02;
    pub const SAMPLED: u32 = 0x04;
    pub const STORAGE: u32 = 0x08;
    pub const COLOR_ATTACHMENT: u32 = 0x10;
    pub const DEPTH_STENCIL_ATTACHMENT: u32 = 0x20;

    /// 指定フラグが含まれているかを返します。
    pub const fn contains(self, flag: u32) -> bool {
        (self.0 & flag) == flag
    }
}

/// 画像アスペクトビットフラグです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct PalImageAspect(pub u32);

impl PalImageAspect {
    pub const COLOR: u32 = 0x01;
    pub const DEPTH: u32 = 0x02;
    pub const STENCIL: u32 = 0x04;
}

/// 画像レイアウト状態です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalImageLayout {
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

/// 画像生成記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalImageDesc {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub dimension: PalImageDimension,
    pub format: PalFormat,
    pub usage: PalImageUsage,
    pub concurrent_sharing: bool,
}

/// 画像ビュー生成記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalImageViewDesc {
    pub image: u64,
    pub format: PalFormat,
    pub dimension: PalImageViewDimension,
    pub aspect: PalImageAspect,
    pub base_mip_level: u32,
    pub mip_level_count: u32,
    pub base_array_layer: u32,
    pub array_layer_count: u32,
}

/// サンプラーフィルタモードです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalFilter {
    Nearest,
    Linear,
}

/// サンプラーアドレスモードです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalAddressMode {
    ClampToEdge,
    Repeat,
    MirrorRepeat,
}

/// 比較演算子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalCompareOp {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

/// サンプラー生成記述子です（浮動小数点値は `+soft-float` 保護のため IEEE-754 bits で保持）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalSamplerDesc {
    pub mag_filter: PalFilter,
    pub min_filter: PalFilter,
    pub mipmap_filter: PalFilter,
    pub address_mode_u: PalAddressMode,
    pub address_mode_v: PalAddressMode,
    pub address_mode_w: PalAddressMode,
    pub lod_min_bits: u32,
    pub lod_max_bits: u32,
    pub compare: Option<PalCompareOp>,
    pub max_anisotropy: u16,
}

/// バッファ／画像／サンプラー統合デスクリプタ更新エントリです。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PalDescriptorBindEntry {
    Buffer {
        binding: u32,
        array_element: u32,
        descriptor_type: PalDescriptorType,
        buffer: u64,
        offset: u64,
        range: u64,
    },
    Image {
        binding: u32,
        array_element: u32,
        descriptor_type: PalDescriptorType,
        image_view: u64,
        layout: PalImageLayout,
        sampler: u64,
    },
    Sampler {
        binding: u32,
        array_element: u32,
        sampler: u64,
    },
}

/// 頂点属性フォーマットです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalVertexFormat {
    Float32,
    Float32x2,
    Float32x3,
    Float32x4,
    Uint32,
    Uint32x2,
    Uint32x3,
    Uint32x4,
    Sint32,
    Sint32x2,
    Sint32x3,
    Sint32x4,
    Unorm8x4,
}

/// 頂点バッファ進行モードです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalVertexStepMode {
    Vertex,
    Instance,
}

/// 頂点属性記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalVertexAttribute {
    pub format: PalVertexFormat,
    pub offset: u32,
    pub shader_location: u32,
}

/// 頂点バッファレイアウト記述子です。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PalVertexBufferLayout {
    pub binding: u32,
    pub array_stride: u32,
    pub step_mode: PalVertexStepMode,
    pub attributes: Vec<PalVertexAttribute>,
}

/// プリミティブトポロジです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalPrimitiveTopology {
    TriangleList,
    TriangleStrip,
    LineList,
    PointList,
}

/// カリングモードです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalCullMode {
    None,
    Front,
    Back,
}

/// 前面判定の巻き方向です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalFrontFace {
    Ccw,
    Cw,
}

/// ブレンド係数です（Dual-Source Blending 対応）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalBlendFactor {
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

/// ブレンド演算です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalBlendOp {
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
}

/// カラーまたはアルファ成分のブレンド設定です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalBlendComponent {
    pub src_factor: PalBlendFactor,
    pub dst_factor: PalBlendFactor,
    pub operation: PalBlendOp,
}

/// カラーアタッチメントブレンド設定です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalBlendState {
    pub color: PalBlendComponent,
    pub alpha: PalBlendComponent,
}

/// カラー出力ターゲット記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalColorTargetState {
    pub format: PalFormat,
    pub blend: Option<PalBlendState>,
    pub write_mask: u32,
}

/// ステンシル操作です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalStencilOp {
    Keep,
    Zero,
    Replace,
    IncrementClamp,
    DecrementClamp,
    Invert,
    IncrementWrap,
    DecrementWrap,
}

/// ステンシル片面ステートです。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalStencilFaceState {
    pub compare: PalCompareOp,
    pub fail_op: PalStencilOp,
    pub depth_fail_op: PalStencilOp,
    pub pass_op: PalStencilOp,
}

/// Depth / Stencil テスト設定です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalDepthStencilState {
    pub format: PalFormat,
    pub depth_write_enabled: bool,
    pub depth_compare: PalCompareOp,
    pub stencil_read_mask: u32,
    pub stencil_write_mask: u32,
    pub stencil_front: PalStencilFaceState,
    pub stencil_back: PalStencilFaceState,
}

/// Graphics パイプライン生成記述子（Dynamic Rendering 固定）です。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PalGraphicsPipelineDesc {
    pub set_layouts: Vec<u64>,
    pub push_constant_size: u32,
    pub pipeline_cache: u64,
    pub vertex_module: u64,
    pub vertex_entry: String,
    pub vertex_buffers: Vec<PalVertexBufferLayout>,
    pub fragment_module: Option<u64>,
    pub fragment_entry: String,
    pub color_targets: Vec<PalColorTargetState>,
    pub topology: PalPrimitiveTopology,
    pub cull_mode: PalCullMode,
    pub front_face: PalFrontFace,
    pub depth_stencil: Option<PalDepthStencilState>,
}

/// アタッチメントロード操作です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalLoadOp {
    Load,
    Clear,
    DontCare,
}

/// アタッチメントストア操作です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalStoreOp {
    Store,
    DontCare,
}

/// Dynamic Rendering カラーアタッチメント記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalRenderColorAttachment {
    pub image_view: u64,
    pub layout: PalImageLayout,
    pub load_op: PalLoadOp,
    pub store_op: PalStoreOp,
    pub clear_raw: [u32; 4],
}

/// Dynamic Rendering Depth / Stencil アタッチメント記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalRenderDepthStencilAttachment {
    pub image_view: u64,
    pub format: PalFormat,
    pub layout: PalImageLayout,
    pub depth_load_op: PalLoadOp,
    pub depth_store_op: PalStoreOp,
    pub depth_clear_bits: u32,
    pub stencil_load_op: PalLoadOp,
    pub stencil_store_op: PalStoreOp,
    pub stencil_clear: u32,
}

/// 2D 整数矩形です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PalRect2D {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// Dynamic Rendering パス開始記述子です。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PalRenderPassDesc {
    pub render_area: PalRect2D,
    pub color_attachments: Vec<PalRenderColorAttachment>,
    pub depth_stencil_attachment: Option<PalRenderDepthStencilAttachment>,
}

/// Viewport 記述子です（全要素 IEEE-754 bits、`+soft-float` 互換）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalViewport {
    pub x_bits: u32,
    pub y_bits: u32,
    pub width_bits: u32,
    pub height_bits: u32,
    pub min_depth_bits: u32,
    pub max_depth_bits: u32,
}

/// インデックスバッファ型です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalIndexType {
    Uint16,
    Uint32,
}

/// 画像メモリバリア記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalImageBarrier {
    pub src_stage: u64,
    pub src_access: u64,
    pub dst_stage: u64,
    pub dst_access: u64,
    pub old_layout: PalImageLayout,
    pub new_layout: PalImageLayout,
    pub image: u64,
    pub aspect: PalImageAspect,
    pub base_mip_level: u32,
    pub mip_level_count: u32,
    pub base_array_layer: u32,
    pub array_layer_count: u32,
}

/// Buffer ⇄ Image 部分矩形転送リージョン記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalBufferImageCopy {
    pub buffer_offset: u64,
    pub buffer_row_length: u32,
    pub buffer_image_height: u32,
    pub aspect: PalImageAspect,
    pub mip_level: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
    pub image_offset: [i32; 3],
    pub image_extent: [u32; 3],
}

/// Image ⇄ Image コピーリージョン記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalImageCopy {
    pub src_aspect: PalImageAspect,
    pub src_mip_level: u32,
    pub src_base_array_layer: u32,
    pub src_layer_count: u32,
    pub src_offset: [i32; 3],
    pub dst_aspect: PalImageAspect,
    pub dst_mip_level: u32,
    pub dst_base_array_layer: u32,
    pub dst_layer_count: u32,
    pub dst_offset: [i32; 3],
    pub extent: [u32; 3],
}
