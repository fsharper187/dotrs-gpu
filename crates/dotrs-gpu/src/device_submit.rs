use alloc::vec::Vec;

use dotrs_gpu_pal::{PalBufferBarrier, PalCommand, PalMemoryBarrier};

use crate::allocator::AllocatorStats;
use crate::capabilities::QueueRole;
use crate::command::{CommandBuffer, RecordedCommand};
use crate::device::{Device, DeviceBackend, DeviceState};
use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::SubmissionTicket;

impl Device {
    /// コマンドバッファを指定キューへ提出し、完了追跡チケットを返します。
    pub fn try_submit(
        &self,
        role: QueueRole,
        cmd_buf: &CommandBuffer,
    ) -> GpuResult<SubmissionTicket> {
        let mut state = self.state.lock();
        let mut pal_cmds = Vec::with_capacity(cmd_buf.commands.len());
        for c in &cmd_buf.commands {
            match c {
                RecordedCommand::BindComputePipeline { pipeline } => {
                    let p = state.pipelines.get(
                        pipeline.index,
                        pipeline.generation,
                        pipeline.device_id,
                    )?;
                    pal_cmds.push(PalCommand::BindComputePipeline {
                        pipeline: p.pipeline_raw,
                    });
                }
                RecordedCommand::BindGroup {
                    pipeline_layout_owner,
                    set_index,
                    bind_group,
                } => {
                    let p = state.pipelines.get(
                        pipeline_layout_owner.index,
                        pipeline_layout_owner.generation,
                        pipeline_layout_owner.device_id,
                    )?;
                    let bg = state.bind_groups.get(
                        bind_group.index,
                        bind_group.generation,
                        bind_group.device_id,
                    )?;
                    pal_cmds.push(PalCommand::BindDescriptorSet {
                        layout: p.layout_raw,
                        set_index: *set_index,
                        descriptor_set: bg.set_raw,
                    });
                }
                RecordedCommand::PushConstants {
                    pipeline_layout_owner,
                    stages,
                    offset,
                    data,
                } => {
                    let p = state.pipelines.get(
                        pipeline_layout_owner.index,
                        pipeline_layout_owner.generation,
                        pipeline_layout_owner.device_id,
                    )?;
                    let end = (*offset as usize).checked_add(data.len()).ok_or_else(|| {
                        GpuError::new(GpuErrorKind::OutOfBounds, "Push Constants が溢れました")
                    })?;
                    if end > p.push_constant_size as usize {
                        return Err(GpuError::new(
                            GpuErrorKind::OutOfBounds,
                            "Push Constants サイズがパイプライン上限を超過しています",
                        ));
                    }
                    pal_cmds.push(PalCommand::PushConstants {
                        layout: p.layout_raw,
                        stages: stages.to_pal(),
                        offset: *offset,
                        data: data.clone(),
                    });
                }
                RecordedCommand::Dispatch { x, y, z } => {
                    pal_cmds.push(PalCommand::Dispatch {
                        x: *x,
                        y: *y,
                        z: *z,
                    });
                }
                RecordedCommand::DispatchIndirect { buffer, offset } => {
                    let b = state
                        .buffers
                        .get(buffer.index, buffer.generation, buffer.device_id)?;
                    pal_cmds.push(PalCommand::DispatchIndirect {
                        buffer: b.raw,
                        offset: *offset,
                    });
                }
                RecordedCommand::CopyBuffer {
                    src,
                    src_offset,
                    dst,
                    dst_offset,
                    size,
                } => {
                    let sb = state
                        .buffers
                        .get(src.index, src.generation, src.device_id)?;
                    let db = state
                        .buffers
                        .get(dst.index, dst.generation, dst.device_id)?;
                    pal_cmds.push(PalCommand::CopyBuffer {
                        src: sb.raw,
                        src_offset: *src_offset,
                        dst: db.raw,
                        dst_offset: *dst_offset,
                        size: *size,
                    });
                }
                RecordedCommand::FillBuffer {
                    buffer,
                    offset,
                    size,
                    value,
                } => {
                    let b = state
                        .buffers
                        .get(buffer.index, buffer.generation, buffer.device_id)?;
                    pal_cmds.push(PalCommand::FillBuffer {
                        buffer: b.raw,
                        offset: *offset,
                        size: *size,
                        value: *value,
                    });
                }
                RecordedCommand::MemoryBarrier {
                    src_stage,
                    src_access,
                    dst_stage,
                    dst_access,
                } => {
                    pal_cmds.push(PalCommand::MemoryBarrier(PalMemoryBarrier {
                        src_stage: src_stage.to_pal(),
                        src_access: src_access.to_pal(),
                        dst_stage: dst_stage.to_pal(),
                        dst_access: dst_access.to_pal(),
                    }));
                }
                RecordedCommand::BufferBarrier {
                    src_stage,
                    src_access,
                    dst_stage,
                    dst_access,
                    buffer,
                    offset,
                    size,
                } => {
                    let b = state
                        .buffers
                        .get(buffer.index, buffer.generation, buffer.device_id)?;
                    pal_cmds.push(PalCommand::BufferBarrier(PalBufferBarrier {
                        src_stage: src_stage.to_pal(),
                        src_access: src_access.to_pal(),
                        dst_stage: dst_stage.to_pal(),
                        dst_access: dst_access.to_pal(),
                        buffer: b.raw,
                        offset: *offset,
                        size: *size,
                    }));
                }
                RecordedCommand::ResetQueryPool {
                    pool,
                    first_query,
                    query_count,
                } => {
                    let q = state
                        .queries
                        .get(pool.index, pool.generation, pool.device_id)?;
                    pal_cmds.push(PalCommand::ResetQueryPool {
                        pool: q.raw,
                        first_query: *first_query,
                        query_count: *query_count,
                    });
                }
                RecordedCommand::WriteTimestamp { pool, stage, query } => {
                    let q = state
                        .queries
                        .get(pool.index, pool.generation, pool.device_id)?;
                    pal_cmds.push(PalCommand::WriteTimestamp {
                        pool: q.raw,
                        stage: stage.to_pal(),
                        query: *query,
                    });
                }
            }
        }

        let ticket = match &mut state.backend {
            DeviceBackend::Vulkan(pal) => {
                SubmissionTicket(pal.submit_commands(role.to_pal(), &pal_cmds)?)
            }
            DeviceBackend::Mock(mock) => mock.submit(&pal_cmds)?,
            DeviceBackend::BareMetal(drv) => {
                SubmissionTicket(drv.submit_compute(0, &[], &[], [1, 1, 1])?)
            }
        };
        state.last_ticket = ticket.0;
        for b in &cmd_buf.referenced_buffers {
            let _ = state
                .buffers
                .mark_used(b.index, b.generation, b.device_id, ticket);
        }
        for bg in &cmd_buf.referenced_bind_groups {
            let _ = state
                .bind_groups
                .mark_used(bg.index, bg.generation, bg.device_id, ticket);
        }
        for l in &cmd_buf.referenced_layouts {
            let _ = state
                .layouts
                .mark_used(l.index, l.generation, l.device_id, ticket);
        }
        for p in &cmd_buf.referenced_pipelines {
            let _ = state
                .pipelines
                .mark_used(p.index, p.generation, p.device_id, ticket);
        }
        for q in &cmd_buf.referenced_queries {
            let _ = state
                .queries
                .mark_used(q.index, q.generation, q.device_id, ticket);
        }
        Ok(ticket)
    }

    /// 指定チケットの GPU 完了を待機し、完了した遅延破棄リソースを回収します。
    pub fn try_wait(&self, ticket: SubmissionTicket, timeout_nanos: u64) -> GpuResult<bool> {
        let ok = {
            let state = self.state.lock();
            match &state.backend {
                DeviceBackend::Vulkan(pal) => pal.wait_ticket(ticket.0, timeout_nanos)?,
                DeviceBackend::BareMetal(drv) => {
                    drv.wait_ticket(ticket.0)?;
                    true
                }
                DeviceBackend::Mock(_) => true,
            }
        };
        if ok {
            let _ = self.try_collect_garbage()?;
        }
        Ok(ok)
    }

    /// デバイス上の全作業完了まで待機し、遅延破棄リソースを回収します。
    pub fn try_wait_idle(&self) -> GpuResult<()> {
        {
            let state = self.state.lock();
            if let DeviceBackend::Vulkan(pal) = &state.backend {
                pal.wait_idle()?;
            }
        }
        let _ = self.try_collect_garbage()?;
        Ok(())
    }

    /// 完了済み Timeline 値に達した遅延破棄リソースを実際に解放・回収します。
    pub fn try_collect_garbage(&self) -> GpuResult<usize> {
        let mut state = self.state.lock();
        let completed = match &state.backend {
            DeviceBackend::Vulkan(pal) => SubmissionTicket(pal.completed_ticket()?),
            DeviceBackend::Mock(mock) => SubmissionTicket(mock.last_ticket),
            DeviceBackend::BareMetal(_) => SubmissionTicket(state.last_ticket),
        };
        let pipelines = state.pipelines.drain_completed(completed);
        let bind_groups = state.bind_groups.drain_completed(completed);
        let layouts = state.layouts.drain_completed(completed);
        let shaders = state.shaders.drain_completed(completed);
        let queries = state.queries.drain_completed(completed);
        let buffers = state.buffers.drain_completed(completed);
        let count = pipelines.len()
            + bind_groups.len()
            + layouts.len()
            + shaders.len()
            + queries.len()
            + buffers.len();

        let DeviceState {
            backend, allocator, ..
        } = &mut *state;
        match backend {
            DeviceBackend::Vulkan(pal) => {
                for p in pipelines {
                    pal.destroy_compute_pipeline(p.layout_raw, p.pipeline_raw);
                }
                for bg in bind_groups {
                    pal.destroy_descriptor_pool(bg.pool_raw);
                }
                for l in layouts {
                    pal.destroy_descriptor_set_layout(l.raw);
                }
                for s in shaders {
                    pal.destroy_shader_module(s.raw);
                }
                for q in queries {
                    pal.destroy_query_pool(q.raw);
                }
                for b in buffers {
                    pal.destroy_buffer(b.raw);
                    if let Some(sub) = b.alloc
                        && let Ok(Some(m)) = allocator.free(sub)
                    {
                        pal.free_memory(m);
                    }
                }
            }
            DeviceBackend::BareMetal(drv) => {
                for s in shaders {
                    let _ = drv.destroy_shader(s.raw);
                }
                for b in buffers {
                    let _ = drv.destroy_buffer(b.raw);
                }
            }
            DeviceBackend::Mock(mock) => {
                for s in shaders {
                    mock.destroy_shader(s.raw);
                }
                for q in queries {
                    mock.destroy_query_pool(q.raw);
                }
                for b in buffers {
                    mock.destroy_buffer(b.raw);
                }
            }
        }
        Ok(count)
    }

    /// 2 経路サブアロケータの現在の稼働統計を返します。
    pub fn allocator_stats(&self) -> AllocatorStats {
        let state = self.state.lock();
        state.allocator.stats()
    }

    /// 未回収の遅延破棄待機リソース件数を返します。
    pub fn pending_retired_count(&self) -> usize {
        let state = self.state.lock();
        state.buffers.retired_count()
            + state.shaders.retired_count()
            + state.layouts.retired_count()
            + state.bind_groups.retired_count()
            + state.pipelines.retired_count()
            + state.queries.retired_count()
    }

    /// `MockBackend` で記録された直接／間接ディスパッチ回数を返します。
    pub fn mock_dispatch_counts(&self) -> Option<(u64, u64)> {
        let state = self.state.lock();
        match &state.backend {
            DeviceBackend::Mock(mock) => Some((mock.dispatch_count, mock.indirect_dispatch_count)),
            _ => None,
        }
    }
}
