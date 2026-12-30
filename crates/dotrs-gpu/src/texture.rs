use dotrs_gpu_pal::{PalAccessFlags, PalPipelineStage};

use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::TextureId;
pub use crate::texture_types::{
    AddressMode, BorderColor, FilterMode, MipmapMode, SamplerDescriptor, TextureAspect,
    TextureDescriptor, TextureDimension, TextureFormat, TextureLayout, TextureUsage,
    TextureViewDescriptor, TextureViewDimension,
};
use crate::types::{AccessFlags, PipelineStage};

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

    /// バッファ開始オフセットを設定します。
    pub const fn with_buffer_offset(mut self, offset: u64) -> Self {
        self.buffer_offset = offset;
        self
    }

    /// 行ストライド（バイト数）を設定します。
    pub const fn with_bytes_per_row(mut self, bytes_per_row: u32) -> Self {
        self.bytes_per_row = bytes_per_row;
        self
    }

    /// 転送先テクセルオフセット `(x, y, z)` を設定します。
    pub const fn with_texture_offset(mut self, x: u32, y: u32, z: u32) -> Self {
        self.texture_offset = (x, y, z);
        self
    }

    /// 対象 Mip レベルを設定します。
    pub const fn with_mip_level(mut self, mip_level: u32) -> Self {
        self.mip_level = mip_level;
        self
    }

    /// 対象配列レイヤ範囲を設定します。
    pub const fn with_array_layers(mut self, base: u32, count: u32) -> Self {
        self.base_array_layer = base;
        self.layer_count = count;
        self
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

/// テクスチャレイアウトが Transfer 専用（SDMA）キューのみで完結可能かを返します。
pub(crate) const fn is_transfer_queue_compatible_layout(layout: TextureLayout) -> bool {
    matches!(
        layout,
        TextureLayout::Undefined | TextureLayout::TransferSrc | TextureLayout::TransferDst
    )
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
