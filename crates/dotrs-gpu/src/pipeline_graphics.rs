use dotrs_gpu_pal::{
    PalCullMode, PalDepthStencilState, PalFrontFace, PalPrimitiveTopology, PalStencilFaceState,
    PalStencilOp, PalVertexAttribute, PalVertexFormat, PalVertexStepMode,
};

use crate::handle::{BindGroupLayoutId, PipelineCacheId, ShaderModuleId};
use crate::render_types::{ColorTargetState, CompareFunction, TextureFormat};

/// 頂点属性フォーマットです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VertexFormat {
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

impl VertexFormat {
    pub(crate) const fn to_pal(self) -> PalVertexFormat {
        match self {
            Self::Float32 => PalVertexFormat::Float32,
            Self::Float32x2 => PalVertexFormat::Float32x2,
            Self::Float32x3 => PalVertexFormat::Float32x3,
            Self::Float32x4 => PalVertexFormat::Float32x4,
            Self::Uint32 => PalVertexFormat::Uint32,
            Self::Uint32x2 => PalVertexFormat::Uint32x2,
            Self::Uint32x3 => PalVertexFormat::Uint32x3,
            Self::Uint32x4 => PalVertexFormat::Uint32x4,
            Self::Sint32 => PalVertexFormat::Sint32,
            Self::Sint32x2 => PalVertexFormat::Sint32x2,
            Self::Sint32x3 => PalVertexFormat::Sint32x3,
            Self::Sint32x4 => PalVertexFormat::Sint32x4,
            Self::Unorm8x4 => PalVertexFormat::Unorm8x4,
        }
    }
}

/// 頂点バッファ進行モードです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VertexStepMode {
    Vertex,
    Instance,
}

impl VertexStepMode {
    pub(crate) const fn to_pal(self) -> PalVertexStepMode {
        match self {
            Self::Vertex => PalVertexStepMode::Vertex,
            Self::Instance => PalVertexStepMode::Instance,
        }
    }
}

/// 頂点属性記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexAttribute {
    pub format: VertexFormat,
    pub offset: u32,
    pub shader_location: u32,
}

impl VertexAttribute {
    pub(crate) const fn to_pal(self) -> PalVertexAttribute {
        PalVertexAttribute {
            format: self.format.to_pal(),
            offset: self.offset,
            shader_location: self.shader_location,
        }
    }
}

/// 頂点バッファレイアウト記述子です。
#[derive(Clone, Copy, Debug)]
pub struct VertexBufferLayout<'a> {
    pub binding: u32,
    pub array_stride: u32,
    pub step_mode: VertexStepMode,
    pub attributes: &'a [VertexAttribute],
}

/// プリミティブトポロジです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrimitiveTopology {
    TriangleList,
    TriangleStrip,
    LineList,
    PointList,
}

impl PrimitiveTopology {
    pub(crate) const fn to_pal(self) -> PalPrimitiveTopology {
        match self {
            Self::TriangleList => PalPrimitiveTopology::TriangleList,
            Self::TriangleStrip => PalPrimitiveTopology::TriangleStrip,
            Self::LineList => PalPrimitiveTopology::LineList,
            Self::PointList => PalPrimitiveTopology::PointList,
        }
    }
}

/// カリングモードです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CullMode {
    None,
    Front,
    Back,
}

impl CullMode {
    pub(crate) const fn to_pal(self) -> PalCullMode {
        match self {
            Self::None => PalCullMode::None,
            Self::Front => PalCullMode::Front,
            Self::Back => PalCullMode::Back,
        }
    }
}

/// 前面巻き方向です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FrontFace {
    Ccw,
    Cw,
}

impl FrontFace {
    pub(crate) const fn to_pal(self) -> PalFrontFace {
        match self {
            Self::Ccw => PalFrontFace::Ccw,
            Self::Cw => PalFrontFace::Cw,
        }
    }
}

/// プリミティブ設定です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrimitiveState {
    pub topology: PrimitiveTopology,
    pub cull_mode: CullMode,
    pub front_face: FrontFace,
}

impl Default for PrimitiveState {
    fn default() -> Self {
        Self {
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            front_face: FrontFace::Ccw,
        }
    }
}

/// ステンシル操作です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StencilOperation {
    Keep,
    Zero,
    Replace,
    IncrementClamp,
    DecrementClamp,
    Invert,
    IncrementWrap,
    DecrementWrap,
}

impl StencilOperation {
    pub(crate) const fn to_pal(self) -> PalStencilOp {
        match self {
            Self::Keep => PalStencilOp::Keep,
            Self::Zero => PalStencilOp::Zero,
            Self::Replace => PalStencilOp::Replace,
            Self::IncrementClamp => PalStencilOp::IncrementClamp,
            Self::DecrementClamp => PalStencilOp::DecrementClamp,
            Self::Invert => PalStencilOp::Invert,
            Self::IncrementWrap => PalStencilOp::IncrementWrap,
            Self::DecrementWrap => PalStencilOp::DecrementWrap,
        }
    }
}

/// ステンシル片面ステートです。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StencilFaceState {
    pub compare: CompareFunction,
    pub fail_op: StencilOperation,
    pub depth_fail_op: StencilOperation,
    pub pass_op: StencilOperation,
}

impl Default for StencilFaceState {
    fn default() -> Self {
        Self {
            compare: CompareFunction::Always,
            fail_op: StencilOperation::Keep,
            depth_fail_op: StencilOperation::Keep,
            pass_op: StencilOperation::Keep,
        }
    }
}

impl StencilFaceState {
    pub(crate) const fn to_pal(self) -> PalStencilFaceState {
        PalStencilFaceState {
            compare: self.compare.to_pal(),
            fail_op: self.fail_op.to_pal(),
            depth_fail_op: self.depth_fail_op.to_pal(),
            pass_op: self.pass_op.to_pal(),
        }
    }
}

/// Depth / Stencil テスト設定です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthStencilState {
    pub format: TextureFormat,
    pub depth_write_enabled: bool,
    pub depth_compare: CompareFunction,
    pub stencil_read_mask: u32,
    pub stencil_write_mask: u32,
    pub stencil_front: StencilFaceState,
    pub stencil_back: StencilFaceState,
}

impl DepthStencilState {
    /// Depth テストのみ（Stencil 無効）の標準設定を生成します。
    pub const fn depth(
        format: TextureFormat,
        depth_write_enabled: bool,
        depth_compare: CompareFunction,
    ) -> Self {
        Self {
            format,
            depth_write_enabled,
            depth_compare,
            stencil_read_mask: 0,
            stencil_write_mask: 0,
            stencil_front: StencilFaceState {
                compare: CompareFunction::Always,
                fail_op: StencilOperation::Keep,
                depth_fail_op: StencilOperation::Keep,
                pass_op: StencilOperation::Keep,
            },
            stencil_back: StencilFaceState {
                compare: CompareFunction::Always,
                fail_op: StencilOperation::Keep,
                depth_fail_op: StencilOperation::Keep,
                pass_op: StencilOperation::Keep,
            },
        }
    }

    pub(crate) const fn to_pal(self) -> PalDepthStencilState {
        PalDepthStencilState {
            format: self.format.to_pal(),
            depth_write_enabled: self.depth_write_enabled,
            depth_compare: self.depth_compare.to_pal(),
            stencil_read_mask: self.stencil_read_mask,
            stencil_write_mask: self.stencil_write_mask,
            stencil_front: self.stencil_front.to_pal(),
            stencil_back: self.stencil_back.to_pal(),
        }
    }
}

/// Vertex ステージ記述子です（`buffers = &[]` で Vertex Pull 描画対応）。
#[derive(Clone, Copy, Debug)]
pub struct VertexState<'a> {
    pub module: ShaderModuleId,
    pub entry_point: &'a str,
    pub buffers: &'a [VertexBufferLayout<'a>],
}

/// Fragment ステージ記述子です（最大 8 枚 MRT 対応）。
#[derive(Clone, Copy, Debug)]
pub struct FragmentState<'a> {
    pub module: ShaderModuleId,
    pub entry_point: &'a str,
    pub targets: &'a [ColorTargetState],
}

/// Dynamic Rendering 対応 `RenderPipeline` 生成記述子です。
#[derive(Clone, Copy, Debug)]
pub struct RenderPipelineDescriptor<'a> {
    pub layouts: &'a [BindGroupLayoutId],
    pub push_constant_size: u32,
    pub vertex: VertexState<'a>,
    pub fragment: Option<FragmentState<'a>>,
    pub primitive: PrimitiveState,
    pub depth_stencil: Option<DepthStencilState>,
    pub cache: Option<PipelineCacheId>,
}

impl<'a> RenderPipelineDescriptor<'a> {
    /// 使用する `PipelineCacheId` を指定します。
    pub const fn with_cache(mut self, cache: PipelineCacheId) -> Self {
        self.cache = Some(cache);
        self
    }
}
