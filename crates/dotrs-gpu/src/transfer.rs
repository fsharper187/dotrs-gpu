use alloc::vec::Vec;

use dotrs_gpu_pal::PalBufferDesc;

use crate::capabilities::QueueRole;
use crate::command::{CommandEncoder, RecordedCommand};
use crate::device::{Device, DeviceBackend, DeviceState};
use crate::device_submit::translate_command_buffer;
use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::{BufferId, SubmissionTicket, TextureId};
use crate::texture::{
    BufferTextureCopyRegion, TextureLayout, TextureUsage, is_transfer_queue_compatible_layout,
    validate_buffer_texture_copy,
};
use crate::types::{BufferUsage, MemoryLocation};

const DEFAULT_STAGING_CHUNK_BYTES: u64 = 4 * 1024 * 1024;

pub(crate) struct StagingChunk {
    pub(crate) raw_buffer: u64,
    pub(crate) memory: u64,
    pub(crate) size: u64,
    pub(crate) cursor: u64,
    pub(crate) last_ticket: SubmissionTicket,
    pub(crate) is_mock: bool,
}

/// 内部再利用 Staging チャンクプールです（完了済みチケット到達時に先頭からリサイクル）。
pub(crate) struct StagingPool {
    chunks: Vec<StagingChunk>,
}

impl StagingPool {
    pub(crate) const fn new() -> Self {
        Self { chunks: Vec::new() }
    }

    pub(crate) fn total_bytes(&self) -> u64 {
        let mut sum = 0u64;
        for c in &self.chunks {
            sum = sum.saturating_add(c.size);
        }
        sum
    }

    pub(crate) fn recycle_completed(&mut self, completed: SubmissionTicket) {
        for c in &mut self.chunks {
            if c.last_ticket <= completed {
                c.cursor = 0;
            }
        }
    }

    pub(crate) fn try_reserve_existing(&mut self, size: u64, align: u64) -> Option<(usize, u64)> {
        let a = align.max(1);
        for (idx, c) in self.chunks.iter_mut().enumerate() {
            let rem = c.cursor % a;
            let off = if rem == 0 {
                c.cursor
            } else {
                c.cursor.checked_add(a.saturating_sub(rem))?
            };
            let end = off.checked_add(size)?;
            if end <= c.size {
                c.cursor = end;
                return Some((idx, off));
            }
        }
        None
    }

    pub(crate) fn push_chunk(&mut self, chunk: StagingChunk) -> usize {
        let idx = self.chunks.len();
        self.chunks.push(chunk);
        idx
    }

    pub(crate) fn get(&self, idx: usize) -> Option<&StagingChunk> {
        self.chunks.get(idx)
    }

    pub(crate) fn get_mut(&mut self, idx: usize) -> Option<&mut StagingChunk> {
        self.chunks.get_mut(idx)
    }

    pub(crate) fn drain_all(&mut self) -> Vec<StagingChunk> {
        core::mem::take(&mut self.chunks)
    }
}

struct BufferWriteItem {
    dst: BufferId,
    dst_offset: u64,
    data: Vec<u8>,
}

struct TextureWriteItem {
    dst: TextureId,
    region: BufferTextureCopyRegion,
    initial_layout: TextureLayout,
    final_layout: TextureLayout,
    data: Vec<u8>,
}

/// 一時 Staging Buffer 手動管理を不要にする一括転送バッチ記述子です。
pub struct TransferBatch {
    buffers: Vec<BufferWriteItem>,
    textures: Vec<TextureWriteItem>,
}

impl Default for TransferBatch {
    fn default() -> Self {
        Self::new()
    }
}

impl TransferBatch {
    /// 空の転送バッチを生成します。
    pub const fn new() -> Self {
        Self {
            buffers: Vec::new(),
            textures: Vec::new(),
        }
    }

    /// 登録済み転送が 0 件かを返します。
    pub fn is_empty(&self) -> bool {
        self.buffers.is_empty() && self.textures.is_empty()
    }

    /// `GpuOnly` 等バッファへの書き込み項目を追加します。
    pub fn try_write_buffer(
        &mut self,
        dst_buffer: BufferId,
        dst_offset: u64,
        data: &[u8],
    ) -> GpuResult<()> {
        if data.is_empty() {
            return Ok(());
        }
        let _ = dst_offset.checked_add(data.len() as u64).ok_or_else(|| {
            GpuError::new(GpuErrorKind::OutOfBounds, "転送オフセットが溢れました")
        })?;
        self.buffers.push(BufferWriteItem {
            dst: dst_buffer,
            dst_offset,
            data: data.to_vec(),
        });
        Ok(())
    }

    /// `Optimal` テクスチャ（部分矩形含む）への書き込み項目を追加します。
    pub fn try_write_texture(
        &mut self,
        dst_texture: TextureId,
        region: BufferTextureCopyRegion,
        initial_layout: TextureLayout,
        final_layout: TextureLayout,
        data: &[u8],
    ) -> GpuResult<()> {
        if data.is_empty() {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "テクスチャ転送データが空です",
            ));
        }
        if final_layout == TextureLayout::Undefined {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "最終レイアウトに TextureLayout::Undefined は指定できません",
            ));
        }
        self.textures.push(TextureWriteItem {
            dst: dst_texture,
            region,
            initial_layout,
            final_layout,
            data: data.to_vec(),
        });
        Ok(())
    }
}

fn lcm_u64(a: u64, b: u64) -> u64 {
    let mut x = a.max(1);
    let mut y = b.max(1);
    while y != 0 {
        let t = x % y;
        x = y;
        y = t;
    }
    (a.max(1) / x).saturating_mul(b.max(1))
}

fn alloc_staging_slice(state: &mut DeviceState, size: u64, align: u64) -> GpuResult<(usize, u64)> {
    if let Some(hit) = state.staging_pool.try_reserve_existing(size, align) {
        return Ok(hit);
    }
    let req_chunk = DEFAULT_STAGING_CHUNK_BYTES.max(size.saturating_add(align));
    let chunk = match &mut state.backend {
        DeviceBackend::Vulkan(pal) => {
            let (raw, req_size, _req_align, type_bits) = pal.create_buffer(PalBufferDesc {
                size: req_chunk,
                usage: BufferUsage::COPY_SRC.to_pal(),
                concurrent_sharing: true,
            })?;
            let (mem_idx, map_host, coherent) = Device::choose_memory_type(
                pal.memory_types(),
                type_bits,
                MemoryLocation::CpuToGpu,
            )?;
            let mc = match pal.allocate_memory(req_size, mem_idx, false, map_host, coherent) {
                Ok(m) => m,
                Err(e) => {
                    pal.destroy_buffer(raw);
                    return Err(GpuError::from(e));
                }
            };
            if let Err(e) = pal.bind_buffer_memory(raw, mc.handle, 0) {
                pal.destroy_buffer(raw);
                pal.free_memory(mc.handle);
                return Err(GpuError::from(e));
            }
            StagingChunk {
                raw_buffer: raw,
                memory: mc.handle,
                size: mc.size,
                cursor: 0,
                last_ticket: SubmissionTicket(0),
                is_mock: false,
            }
        }
        DeviceBackend::Mock(mock) => {
            let (raw, _) = mock.create_buffer(crate::types::BufferDescriptor::new(
                req_chunk,
                BufferUsage::COPY_SRC,
                MemoryLocation::CpuToGpu,
            ))?;
            StagingChunk {
                raw_buffer: raw,
                memory: 0,
                size: req_chunk,
                cursor: 0,
                last_ticket: SubmissionTicket(0),
                is_mock: true,
            }
        }
        DeviceBackend::BareMetal(drv) => {
            let raw = drv.create_buffer(req_chunk, BufferUsage::COPY_SRC.0)?;
            StagingChunk {
                raw_buffer: raw,
                memory: 0,
                size: req_chunk,
                cursor: 0,
                last_ticket: SubmissionTicket(0),
                is_mock: false,
            }
        }
    };
    let _idx = state.staging_pool.push_chunk(chunk);
    state
        .staging_pool
        .try_reserve_existing(size, align)
        .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfMemory, "Staging 領域確保に失敗しました"))
}

fn write_staging_bytes(
    state: &mut DeviceState,
    chunk_idx: usize,
    offset: u64,
    data: &[u8],
) -> GpuResult<()> {
    let (raw_buf, memory) = state
        .staging_pool
        .get(chunk_idx)
        .map(|c| (c.raw_buffer, c.memory))
        .ok_or_else(|| GpuError::new(GpuErrorKind::InvalidHandle, "Staging チャンク不在"))?;
    match &mut state.backend {
        DeviceBackend::Vulkan(pal) => Ok(pal.try_write_mapped_bytes(memory, offset, data)?),
        DeviceBackend::Mock(mock) => mock.write_buffer(raw_buf, offset, data),
        DeviceBackend::BareMetal(drv) => Ok(drv.write_buffer(raw_buf, offset, data)?),
    }
}

impl Device {
    /// 複数 Buffer / Texture 書き込みを内部 Staging プール経由で一括提出します。
    pub fn try_submit_transfer_batch(
        &self,
        batch: &TransferBatch,
        queue_role: QueueRole,
        wait_tickets: &[SubmissionTicket],
    ) -> GpuResult<SubmissionTicket> {
        let mut state = self.state.lock();
        let completed = match &state.backend {
            DeviceBackend::Vulkan(pal) => SubmissionTicket(pal.completed_ticket()?),
            DeviceBackend::Mock(mock) => SubmissionTicket(mock.last_ticket),
            DeviceBackend::BareMetal(_) => SubmissionTicket(state.last_ticket),
        };
        for &wt in wait_tickets {
            if wt.0 > state.last_ticket {
                return Err(GpuError::new(
                    GpuErrorKind::InvalidCommandState,
                    "未発行の wait_ticket が指定されました",
                ));
            }
        }
        state.staging_pool.recycle_completed(completed);

        if batch.is_empty() {
            return Ok(completed);
        }

        // 1. 全項目のハンドル・Usage・境界・レイアウトを副作用なしで事前検証する。
        let mut need_gfx_compute_stage = false;
        let mut buf_targets: Vec<(u64, u64, u64)> = Vec::with_capacity(batch.buffers.len());
        for bi in &batch.buffers {
            let b = state
                .buffers
                .get(bi.dst.index, bi.dst.generation, bi.dst.device_id)?;
            if !b.usage.contains(BufferUsage::COPY_DST) {
                return Err(GpuError::new(
                    GpuErrorKind::InvalidDescriptor,
                    "TransferBatch バッファには BufferUsage::COPY_DST が必要です",
                ));
            }
            let end = bi
                .dst_offset
                .checked_add(bi.data.len() as u64)
                .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfBounds, "転送範囲が溢れました"))?;
            if end > b.size {
                return Err(GpuError::new(
                    GpuErrorKind::OutOfBounds,
                    "TransferBatch バッファ書き込みが境界外です",
                ));
            }
            buf_targets.push((b.raw, bi.dst_offset, bi.data.len() as u64));
        }

        let mut tex_targets: Vec<(
            u64,
            crate::texture::TextureDescriptor,
            BufferTextureCopyRegion,
        )> = Vec::with_capacity(batch.textures.len());
        for ti in &batch.textures {
            let t = state
                .textures
                .get(ti.dst.index, ti.dst.generation, ti.dst.device_id)?;
            if !t.desc.usage.contains(TextureUsage::COPY_DST) {
                return Err(GpuError::new(
                    GpuErrorKind::InvalidDescriptor,
                    "TransferBatch テクスチャには TextureUsage::COPY_DST が必要です",
                ));
            }
            let mut probe_reg = ti.region;
            probe_reg.buffer_offset = 0;
            let _ = validate_buffer_texture_copy(t.desc, ti.data.len() as u64, &probe_reg)?;
            if !is_transfer_queue_compatible_layout(ti.initial_layout)
                || !is_transfer_queue_compatible_layout(ti.final_layout)
            {
                need_gfx_compute_stage = true;
            }
            let raw_img = state
                .image_cores
                .iter()
                .find(|c| c.uid == t.uid)
                .map(|c| c.raw_image)
                .ok_or_else(|| GpuError::new(GpuErrorKind::InvalidHandle, "ImageCore 不在"))?;
            tex_targets.push((raw_img, t.desc, ti.region));
        }

        // 2. SDMA 専用キューで描画/計算レイアウト遷移が要求された場合は Unified へ安全ルーティング。
        let eff_role = match &state.backend {
            DeviceBackend::Vulkan(pal) => {
                if queue_role == QueueRole::DedicatedTransfer
                    && need_gfx_compute_stage
                    && (!pal.queue_supports_graphics(queue_role.to_pal())
                        || !pal.queue_supports_compute(queue_role.to_pal()))
                {
                    QueueRole::Unified
                } else {
                    queue_role
                }
            }
            _ => queue_role,
        };

        // 3. Staging プールへ整列コピーし、コマンド配列を構築する。
        let copy_align = self.optimal_buffer_copy_offset_alignment.max(4);
        let mut pal_cmds: Vec<dotrs_gpu_pal::PalCommand> = Vec::new();
        let mut touched_chunks: Vec<usize> = Vec::new();

        // テクスチャ事前バリア -> TransferDst
        if !batch.textures.is_empty() {
            let mut pre_bars = Vec::with_capacity(batch.textures.len());
            for (ti, &(raw_img, tex_desc, _)) in batch.textures.iter().zip(tex_targets.iter()) {
                let (src_stage, src_access) =
                    crate::texture::layout_stage_access(ti.initial_layout, true);
                let (dst_stage, dst_access) =
                    crate::texture::layout_stage_access(TextureLayout::TransferDst, false);
                pre_bars.push(dotrs_gpu_pal::PalImageBarrier {
                    src_stage: src_stage.0,
                    src_access: src_access.0,
                    dst_stage: dst_stage.0,
                    dst_access: dst_access.0,
                    old_layout: ti.initial_layout.to_pal(),
                    new_layout: dotrs_gpu_pal::PalImageLayout::TransferDst,
                    image: raw_img,
                    aspect: crate::texture::TextureAspect::Auto.resolve_for_format(tex_desc.format),
                    base_mip_level: ti.region.mip_level,
                    mip_level_count: 1,
                    base_array_layer: ti.region.base_array_layer,
                    array_layer_count: ti.region.layer_count,
                });
            }
            pal_cmds.push(dotrs_gpu_pal::PalCommand::ImageBarriers(pre_bars));
        }

        // Buffer コピー
        for (bi, &(dst_raw, dst_off, len)) in batch.buffers.iter().zip(buf_targets.iter()) {
            let (chunk_idx, st_off) = alloc_staging_slice(&mut state, len, copy_align)?;
            write_staging_bytes(&mut state, chunk_idx, st_off, &bi.data)?;
            if !touched_chunks.contains(&chunk_idx) {
                touched_chunks.push(chunk_idx);
            }
            let src_raw = state
                .staging_pool
                .get(chunk_idx)
                .map(|c| c.raw_buffer)
                .unwrap_or(0);
            pal_cmds.push(dotrs_gpu_pal::PalCommand::CopyBuffer {
                src: src_raw,
                src_offset: st_off,
                dst: dst_raw,
                dst_offset: dst_off,
                size: len,
            });
        }

        // Texture コピー
        for (ti, &(raw_img, tex_desc, mut region)) in batch.textures.iter().zip(tex_targets.iter())
        {
            let bpb = tex_desc.format.bytes_per_block() as u64;
            let align = lcm_u64(copy_align, bpb);
            let len = ti.data.len() as u64;
            let (chunk_idx, st_off) = alloc_staging_slice(&mut state, len, align)?;
            write_staging_bytes(&mut state, chunk_idx, st_off, &ti.data)?;
            if !touched_chunks.contains(&chunk_idx) {
                touched_chunks.push(chunk_idx);
            }
            let src_raw = state
                .staging_pool
                .get(chunk_idx)
                .map(|c| c.raw_buffer)
                .unwrap_or(0);
            region.buffer_offset = st_off;
            let (row_len, img_h, _) =
                validate_buffer_texture_copy(tex_desc, st_off.saturating_add(len), &region)?;
            pal_cmds.push(dotrs_gpu_pal::PalCommand::CopyBufferToImage {
                src_buffer: src_raw,
                dst_image: raw_img,
                dst_layout: dotrs_gpu_pal::PalImageLayout::TransferDst,
                regions: alloc::vec![dotrs_gpu_pal::PalBufferImageCopy {
                    buffer_offset: st_off,
                    buffer_row_length: row_len,
                    buffer_image_height: img_h,
                    aspect: region.aspect.resolve_for_format(tex_desc.format),
                    mip_level: region.mip_level,
                    base_array_layer: region.base_array_layer,
                    layer_count: region.layer_count,
                    image_offset: [
                        region.texture_offset.0 as i32,
                        region.texture_offset.1 as i32,
                        region.texture_offset.2 as i32,
                    ],
                    image_extent: [
                        region.texture_extent.0,
                        region.texture_extent.1,
                        region.texture_extent.2,
                    ],
                }],
            });
        }

        // テクスチャ事後バリア -> final_layout
        if !batch.textures.is_empty() {
            let mut post_bars = Vec::with_capacity(batch.textures.len());
            for (ti, &(raw_img, tex_desc, _)) in batch.textures.iter().zip(tex_targets.iter()) {
                let (src_stage, src_access) =
                    crate::texture::layout_stage_access(TextureLayout::TransferDst, true);
                let (dst_stage, dst_access) =
                    crate::texture::layout_stage_access(ti.final_layout, false);
                post_bars.push(dotrs_gpu_pal::PalImageBarrier {
                    src_stage: src_stage.0,
                    src_access: src_access.0,
                    dst_stage: dst_stage.0,
                    dst_access: dst_access.0,
                    old_layout: dotrs_gpu_pal::PalImageLayout::TransferDst,
                    new_layout: ti.final_layout.to_pal(),
                    image: raw_img,
                    aspect: crate::texture::TextureAspect::Auto.resolve_for_format(tex_desc.format),
                    base_mip_level: ti.region.mip_level,
                    mip_level_count: 1,
                    base_array_layer: ti.region.base_array_layer,
                    array_layer_count: ti.region.layer_count,
                });
            }
            pal_cmds.push(dotrs_gpu_pal::PalCommand::ImageBarriers(post_bars));
        }

        let wait_raw: Vec<u64> = wait_tickets.iter().map(|t| t.0).collect();
        let ticket = match &mut state.backend {
            DeviceBackend::Vulkan(pal) => SubmissionTicket(pal.submit_commands_with_waits(
                eff_role.to_pal(),
                &pal_cmds,
                &wait_raw,
            )?),
            DeviceBackend::Mock(mock) => mock.submit(&pal_cmds)?,
            DeviceBackend::BareMetal(drv) => {
                SubmissionTicket(drv.submit_compute(0, &[], &[], [1, 1, 1])?)
            }
        };
        state.last_ticket = ticket.0;

        for cidx in touched_chunks {
            if let Some(chunk) = state.staging_pool.get_mut(cidx)
                && ticket > chunk.last_ticket
            {
                chunk.last_ticket = ticket;
            }
        }
        for bi in &batch.buffers {
            let _ =
                state
                    .buffers
                    .mark_used(bi.dst.index, bi.dst.generation, bi.dst.device_id, ticket);
        }
        for ti in &batch.textures {
            if let Ok(t) = state
                .textures
                .get_mut(ti.dst.index, ti.dst.generation, ti.dst.device_id)
            {
                let mip_total = t.desc.mip_level_count as usize;
                for li in 0..ti.region.layer_count {
                    let layer = ti.region.base_array_layer.saturating_add(li);
                    let idx = (layer as usize)
                        .saturating_mul(mip_total)
                        .saturating_add(ti.region.mip_level as usize);
                    if let Some(slot) = t.subresource_layouts.get_mut(idx) {
                        *slot = ti.final_layout;
                    }
                }
            }
            let _ =
                state
                    .textures
                    .mark_used(ti.dst.index, ti.dst.generation, ti.dst.device_id, ticket);
            crate::device_submit::mark_image_core_used(&mut state, ti.dst, ticket);
        }
        Ok(ticket)
    }

    /// 複数 `wait_tickets` を待機して指定キュー役割へコマンドを提出します。
    pub fn try_submit_on_queue(
        &self,
        role: QueueRole,
        encoder: CommandEncoder,
        wait_tickets: &[SubmissionTicket],
    ) -> GpuResult<SubmissionTicket> {
        let cmd_buf = encoder.try_finish()?;
        let mut state = self.state.lock();
        for &wt in wait_tickets {
            if wt.0 > state.last_ticket {
                return Err(GpuError::new(
                    GpuErrorKind::InvalidCommandState,
                    "未発行の wait_ticket が指定されました",
                ));
            }
        }
        let (pal_cmds, extra_views) =
            translate_command_buffer(&mut state, &cmd_buf, self.capabilities.draw_indirect_count)?;
        let wait_raw: Vec<u64> = wait_tickets.iter().map(|t| t.0).collect();
        let ticket = match &mut state.backend {
            DeviceBackend::Vulkan(pal) => SubmissionTicket(pal.submit_commands_with_waits(
                role.to_pal(),
                &pal_cmds,
                &wait_raw,
            )?),
            DeviceBackend::Mock(mock) => mock.submit(&pal_cmds)?,
            DeviceBackend::BareMetal(drv) => {
                SubmissionTicket(drv.submit_compute(0, &[], &[], [1, 1, 1])?)
            }
        };
        state.last_ticket = ticket.0;
        crate::device_submit::mark_cb_resources_used(&mut state, &cmd_buf, &extra_views, ticket);
        Ok(ticket)
    }
}

pub(crate) fn _keep_recorded_cmd_ref(c: &RecordedCommand) -> bool {
    matches!(c, RecordedCommand::EndRenderPass)
}
