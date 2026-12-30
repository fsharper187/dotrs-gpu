use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use dotrs::System::Threading::Mutex;

use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::SubmissionTicket;
use crate::mock_gfx::{MockImage, MockRenderStats, MockView};
use crate::mock_v1::MockPipelineCache;
use crate::types::{BufferDescriptor, BufferUsage};
use dotrs_gpu_pal::PalCommand;

pub(crate) struct MockBuffer {
    pub(crate) size: u64,
    pub(crate) _usage: BufferUsage,
    pub(crate) data: Arc<Mutex<Vec<u8>>>,
    pub(crate) bda: u64,
    pub(crate) shared_token: Option<u64>,
}

/// 実 GPU なしでハンドル・転送・コマンド状態・ディスパッチを検証する軽量モックです。
pub(crate) struct MockState {
    next_id: u64,
    next_bda: u64,
    pub(crate) buffers: Vec<(u64, MockBuffer)>,
    shaders: Vec<u64>,
    queries: Vec<(u64, Vec<u64>)>,
    pub(crate) images: Vec<(u64, MockImage)>,
    pub(crate) image_views: Vec<MockView>,
    pub(crate) pipeline_caches: Vec<MockPipelineCache>,
    pub(crate) shared_ext_mem: Vec<(u64, Arc<Mutex<Vec<u8>>>)>,
    pub(crate) dispatch_count: u64,
    pub(crate) indirect_dispatch_count: u64,
    pub(crate) render_stats: MockRenderStats,
    pub(crate) last_ticket: u64,
}

impl MockState {
    pub(crate) const fn new() -> Self {
        Self {
            next_id: 1,
            next_bda: 0x0000_1000_0000_0000,
            buffers: Vec::new(),
            shaders: Vec::new(),
            queries: Vec::new(),
            images: Vec::new(),
            image_views: Vec::new(),
            pipeline_caches: Vec::new(),
            shared_ext_mem: Vec::new(),
            dispatch_count: 0,
            indirect_dispatch_count: 0,
            render_stats: MockRenderStats {
                render_pass_count: 0,
                draw_count: 0,
                indirect_draw_count: 0,
                texture_barrier_count: 0,
            },
            last_ticket: 0,
        }
    }

    pub(crate) fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    pub(crate) fn create_buffer(&mut self, desc: BufferDescriptor) -> GpuResult<(u64, u64)> {
        let len = usize::try_from(desc.size).map_err(|_| {
            GpuError::new(
                GpuErrorKind::OutOfMemory,
                "モックバッファサイズが上限超過です",
            )
        })?;
        let id = self.alloc_id();
        let bda = if desc.usage.contains(BufferUsage::SHADER_DEVICE_ADDRESS) {
            let addr = self.next_bda;
            self.next_bda = self.next_bda.saturating_add(desc.size.max(256));
            addr
        } else {
            0
        };
        self.buffers.push((
            id,
            MockBuffer {
                size: desc.size,
                _usage: desc.usage,
                data: Arc::new(Mutex::new(vec![0u8; len])),
                bda,
                shared_token: None,
            },
        ));
        Ok((id, bda))
    }

    pub(crate) fn destroy_buffer(&mut self, id: u64) {
        if let Some(pos) = self.buffers.iter().position(|(k, _)| *k == id) {
            let _ = self.buffers.swap_remove(pos);
        }
    }

    pub(crate) fn write_buffer(&mut self, id: u64, offset: u64, data: &[u8]) -> GpuResult<()> {
        let (_, buf) = self
            .buffers
            .iter_mut()
            .find(|(k, _)| *k == id)
            .ok_or_else(|| {
                GpuError::new(
                    GpuErrorKind::InvalidHandle,
                    "モックバッファが見つかりません",
                )
            })?;
        let start = usize::try_from(offset).map_err(|_| {
            GpuError::new(GpuErrorKind::OutOfBounds, "書き込みオフセットが範囲外です")
        })?;
        let end = start
            .checked_add(data.len())
            .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfBounds, "書き込み長が溢れました"))?;
        let mut locked = buf.data.lock();
        let target = locked.get_mut(start..end).ok_or_else(|| {
            GpuError::new(
                GpuErrorKind::OutOfBounds,
                "モックバッファ書き込みが境界外です",
            )
        })?;
        target.copy_from_slice(data);
        Ok(())
    }

    pub(crate) fn read_buffer(&self, id: u64, offset: u64, out: &mut [u8]) -> GpuResult<()> {
        let (_, buf) = self.buffers.iter().find(|(k, _)| *k == id).ok_or_else(|| {
            GpuError::new(
                GpuErrorKind::InvalidHandle,
                "モックバッファが見つかりません",
            )
        })?;
        let start = usize::try_from(offset).map_err(|_| {
            GpuError::new(GpuErrorKind::OutOfBounds, "読み取りオフセットが範囲外です")
        })?;
        let end = start
            .checked_add(out.len())
            .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfBounds, "読み取り長が溢れました"))?;
        let locked = buf.data.lock();
        let src = locked.get(start..end).ok_or_else(|| {
            GpuError::new(
                GpuErrorKind::OutOfBounds,
                "モックバッファ読み取りが境界外です",
            )
        })?;
        out.copy_from_slice(src);
        Ok(())
    }

    pub(crate) fn buffer_device_address(&self, id: u64) -> GpuResult<u64> {
        let (_, buf) = self.buffers.iter().find(|(k, _)| *k == id).ok_or_else(|| {
            GpuError::new(
                GpuErrorKind::InvalidHandle,
                "モックバッファが見つかりません",
            )
        })?;
        if buf.bda == 0 {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "SHADER_DEVICE_ADDRESS 用途が付与されていません",
            ));
        }
        Ok(buf.bda)
    }

    pub(crate) fn create_shader(&mut self) -> u64 {
        let id = self.alloc_id();
        self.shaders.push(id);
        id
    }

    pub(crate) fn destroy_shader(&mut self, id: u64) {
        if let Some(pos) = self.shaders.iter().position(|k| *k == id) {
            let _ = self.shaders.swap_remove(pos);
        }
    }

    pub(crate) fn create_query_pool(&mut self, count: u32) -> u64 {
        let id = self.alloc_id();
        self.queries.push((id, vec![0u64; count as usize]));
        id
    }

    pub(crate) fn destroy_query_pool(&mut self, id: u64) {
        if let Some(pos) = self.queries.iter().position(|(k, _)| *k == id) {
            let _ = self.queries.swap_remove(pos);
        }
    }

    pub(crate) fn read_query_results(
        &self,
        id: u64,
        first: u32,
        count: u32,
    ) -> GpuResult<Vec<u64>> {
        let (_, vals) = self.queries.iter().find(|(k, _)| *k == id).ok_or_else(|| {
            GpuError::new(
                GpuErrorKind::InvalidHandle,
                "モッククエリプールが見つかりません",
            )
        })?;
        let start = first as usize;
        let end = start
            .checked_add(count as usize)
            .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfBounds, "クエリ範囲が溢れました"))?;
        let slice = vals
            .get(start..end)
            .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfBounds, "クエリ範囲が境界外です"))?;
        Ok(slice.to_vec())
    }

    pub(crate) fn submit(&mut self, commands: &[PalCommand]) -> GpuResult<SubmissionTicket> {
        let mut tick_val = 100u64;
        for cmd in commands {
            match cmd {
                PalCommand::CopyBuffer {
                    src,
                    src_offset,
                    dst,
                    dst_offset,
                    size,
                } => {
                    let sz = usize::try_from(*size).map_err(|_| {
                        GpuError::new(GpuErrorKind::OutOfBounds, "コピー長が範囲外です")
                    })?;
                    let mut tmp = vec![0u8; sz];
                    self.read_buffer(*src, *src_offset, &mut tmp)?;
                    self.write_buffer(*dst, *dst_offset, &tmp)?;
                }
                PalCommand::FillBuffer {
                    buffer,
                    offset,
                    size,
                    value,
                } => {
                    let (_, buf) = self
                        .buffers
                        .iter_mut()
                        .find(|(k, _)| *k == *buffer)
                        .ok_or_else(|| {
                            GpuError::new(
                                GpuErrorKind::InvalidHandle,
                                "モックバッファが見つかりません",
                            )
                        })?;
                    let start = usize::try_from(*offset).map_err(|_| {
                        GpuError::new(GpuErrorKind::OutOfBounds, "fill オフセットが範囲外です")
                    })?;
                    let len = if *size == u64::MAX {
                        buf.size.saturating_sub(*offset)
                    } else {
                        *size
                    };
                    let len_usize = usize::try_from(len).map_err(|_| {
                        GpuError::new(GpuErrorKind::OutOfBounds, "fill 長が範囲外です")
                    })?;
                    let end = start.checked_add(len_usize).ok_or_else(|| {
                        GpuError::new(GpuErrorKind::OutOfBounds, "fill 範囲が溢れました")
                    })?;
                    let mut locked = buf.data.lock();
                    let target = locked.get_mut(start..end).ok_or_else(|| {
                        GpuError::new(GpuErrorKind::OutOfBounds, "fill 範囲が境界外です")
                    })?;
                    let pattern = value.to_le_bytes();
                    for (i, byte) in target.iter_mut().enumerate() {
                        if let Some(&b) = pattern.get(i & 3) {
                            *byte = b;
                        }
                    }
                }
                PalCommand::Dispatch { .. } => {
                    self.dispatch_count = self.dispatch_count.saturating_add(1);
                    tick_val = tick_val.saturating_add(50);
                }
                PalCommand::DispatchIndirect { .. } => {
                    self.indirect_dispatch_count = self.indirect_dispatch_count.saturating_add(1);
                    tick_val = tick_val.saturating_add(50);
                }
                PalCommand::WriteTimestamp { pool, query, .. } => {
                    if let Some((_, vals)) = self.queries.iter_mut().find(|(k, _)| *k == *pool) {
                        if let Some(slot) = vals.get_mut(*query as usize) {
                            *slot = tick_val;
                        }
                    }
                    tick_val = tick_val.saturating_add(25);
                }
                PalCommand::ResetQueryPool {
                    pool,
                    first_query,
                    query_count,
                } => {
                    if let Some((_, vals)) = self.queries.iter_mut().find(|(k, _)| *k == *pool) {
                        let s = *first_query as usize;
                        let e = s.saturating_add(*query_count as usize);
                        if let Some(slice) = vals.get_mut(s..e) {
                            for v in slice {
                                *v = 0;
                            }
                        }
                    }
                }
                _ => {
                    let _ = self.apply_gfx_command(cmd)?;
                }
            }
        }
        self.last_ticket = self.last_ticket.saturating_add(1);
        Ok(SubmissionTicket(self.last_ticket))
    }
}
