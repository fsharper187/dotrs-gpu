use alloc::vec::Vec;

use dotrs_gpu_pal::{PalBufferBarrier, PalCommand, PalMemoryBarrier};

use crate::allocator::AllocatorStats;
use crate::capabilities::QueueRole;
use crate::command::{CommandBuffer, RecordedCommand};
use crate::device::{Device, DeviceBackend, DeviceResourceStats, DeviceState};
use crate::device_submit_gfx::translate_gfx_command;
use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::{SubmissionTicket, TextureViewId};
use crate::mock_gfx::MockRenderStats;

pub(crate) fn translate_command_buffer(
    state: &mut DeviceState,
    cmd_buf: &CommandBuffer,
    dic_ok: bool,
) -> GpuResult<(Vec<PalCommand>, Vec<TextureViewId>)> {
    let mut pal_cmds = Vec::with_capacity(cmd_buf.commands.len());
    let mut extra_views = Vec::new();
    for c in &cmd_buf.commands {
        if translate_gfx_command(state, c, &mut pal_cmds, &mut extra_views, dic_ok)? {
            continue;
        }
        match c {
            RecordedCommand::BindComputePipeline { pipeline } => {
                let p =
                    state
                        .pipelines
                        .get(pipeline.index, pipeline.generation, pipeline.device_id)?;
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
            RecordedCommand::BindComputeBindless {
                pipeline_layout_owner,
                set_index,
                table,
            } => {
                let p = state.pipelines.get(
                    pipeline_layout_owner.index,
                    pipeline_layout_owner.generation,
                    pipeline_layout_owner.device_id,
                )?;
                let bt =
                    state
                        .bindless_tables
                        .get(table.index, table.generation, table.device_id)?;
                pal_cmds.push(PalCommand::BindDescriptorSet {
                    layout: p.layout_raw,
                    set_index: *set_index,
                    descriptor_set: bt.set_raw,
                });
            }
            RecordedCommand::BindRenderBindless {
                pipeline_layout_owner,
                set_index,
                table,
            } => {
                let p = state.render_pipelines.get(
                    pipeline_layout_owner.index,
                    pipeline_layout_owner.generation,
                    pipeline_layout_owner.device_id,
                )?;
                let bt =
                    state
                        .bindless_tables
                        .get(table.index, table.generation, table.device_id)?;
                pal_cmds.push(PalCommand::BindGraphicsDescriptorSet {
                    layout: p.layout_raw,
                    set_index: *set_index,
                    descriptor_set: bt.set_raw,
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
            _ => {}
        }
    }
    Ok((pal_cmds, extra_views))
}

impl Device {
    /// コマンドバッファを指定キューへ提出し、完了追跡チケットを返します。
    pub fn try_submit(
        &self,
        role: QueueRole,
        cmd_buf: &CommandBuffer,
    ) -> GpuResult<SubmissionTicket> {
        let mut state = self.state.lock();
        let (pal_cmds, extra_views) =
            translate_command_buffer(&mut state, cmd_buf, self.capabilities.draw_indirect_count)?;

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
        mark_cb_resources_used(&mut state, cmd_buf, &extra_views, ticket);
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
        let render_pipelines = state.render_pipelines.drain_completed(completed);
        let pipelines = state.pipelines.drain_completed(completed);
        let pipeline_caches = state.pipeline_caches.drain_completed(completed);
        let bindless_tables = state.bindless_tables.drain_completed(completed);
        let bind_groups = state.bind_groups.drain_completed(completed);
        let layouts = state.layouts.drain_completed(completed);
        let shaders = state.shaders.drain_completed(completed);
        let samplers = state.samplers.drain_completed(completed);
        // 厳格順序: 子 TextureView を先に物理破棄してから親 ImageCore の参照カウントを減らす
        let views = state.texture_views.drain_completed(completed);
        for v in &views {
            if let Some(c) = state.image_cores.iter_mut().find(|c| c.uid == v.parent_uid) {
                c.active_views = c.active_views.saturating_sub(1);
            }
        }
        let textures = state.textures.drain_completed(completed);
        let mut ready_images = Vec::new();
        let mut keep_images = Vec::new();
        let all_images = core::mem::take(&mut state.image_cores);
        for ic in all_images {
            if !ic.swapchain_owned
                && ic.texture_retired
                && ic.active_views == 0
                && ic.last_ticket <= completed
            {
                ready_images.push(ic);
            } else {
                keep_images.push(ic);
            }
        }
        state.image_cores = keep_images;
        let queries = state.queries.drain_completed(completed);
        let buffers = state.buffers.drain_completed(completed);
        let mut ready_swapchains = Vec::new();
        let mut keep_swapchains = Vec::new();
        let all_retired_swps = core::mem::take(&mut state.retired_swapchains);
        for rs in all_retired_swps {
            if rs.ticket <= completed {
                ready_swapchains.push(rs);
            } else {
                keep_swapchains.push(rs);
            }
        }
        state.retired_swapchains = keep_swapchains;
        let count = render_pipelines.len()
            + pipelines.len()
            + pipeline_caches.len()
            + bindless_tables.len()
            + bind_groups.len()
            + layouts.len()
            + shaders.len()
            + samplers.len()
            + views.len()
            + textures.len()
            + ready_images.len()
            + queries.len()
            + buffers.len()
            + ready_swapchains.len();

        let DeviceState {
            backend,
            allocator,
            surfaces,
            ..
        } = &mut *state;
        crate::device_swapchain::destroy_retired_swapchains_raw(
            backend,
            surfaces,
            ready_swapchains,
        );
        match backend {
            DeviceBackend::Vulkan(pal) => {
                for rp in render_pipelines {
                    pal.destroy_graphics_pipeline(rp.layout_raw, rp.pipeline_raw);
                }
                for p in pipelines {
                    pal.destroy_compute_pipeline(p.layout_raw, p.pipeline_raw);
                }
                for pc in pipeline_caches {
                    pal.destroy_pipeline_cache(pc.raw);
                }
                for bt in bindless_tables {
                    pal.destroy_descriptor_pool(bt.pool_raw);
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
                for sp in samplers {
                    pal.destroy_sampler(sp.raw);
                }
                for v in views {
                    if !v.swapchain_owned {
                        pal.destroy_image_view(v.raw_view);
                    }
                }
                for ic in ready_images {
                    if !ic.swapchain_owned {
                        pal.destroy_image(ic.raw_image);
                    }
                    if let Some(sub) = ic.alloc
                        && let Ok(Some(m)) = allocator.free(sub)
                    {
                        pal.free_memory(m);
                    }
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
                for rp in render_pipelines {
                    let _ = drv.destroy_graphics_pipeline(rp.layout_raw, rp.pipeline_raw);
                }
                for s in shaders {
                    let _ = drv.destroy_shader(s.raw);
                }
                for sp in samplers {
                    let _ = drv.destroy_sampler(sp.raw);
                }
                for v in views {
                    if !v.swapchain_owned {
                        let _ = drv.destroy_image_view(v.raw_view);
                    }
                }
                for ic in ready_images {
                    if !ic.swapchain_owned {
                        let _ = drv.destroy_image(ic.raw_image);
                    }
                }
                for b in buffers {
                    let _ = drv.destroy_buffer(b.raw);
                }
            }
            DeviceBackend::Mock(mock) => {
                for pc in pipeline_caches {
                    mock.destroy_pipeline_cache(pc.raw);
                }
                for s in shaders {
                    mock.destroy_shader(s.raw);
                }
                for v in views {
                    if !v.swapchain_owned {
                        mock.destroy_image_view(v.raw_view);
                    }
                }
                for ic in ready_images {
                    if !ic.swapchain_owned {
                        mock.destroy_image(ic.raw_image);
                    }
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
            + state.bindless_tables.retired_count()
            + state.pipelines.retired_count()
            + state.render_pipelines.retired_count()
            + state.pipeline_caches.retired_count()
            + state.textures.retired_count()
            + state.texture_views.retired_count()
            + state.samplers.retired_count()
            + state.queries.retired_count()
            + state.retired_swapchains.len()
    }

    /// 現在のデバイス診断テレメトリスナップショットを返します。
    pub fn try_resource_stats(&self) -> GpuResult<DeviceResourceStats> {
        let state = self.state.lock();
        let completed_ticket = match &state.backend {
            DeviceBackend::Vulkan(pal) => SubmissionTicket(pal.completed_ticket()?),
            DeviceBackend::Mock(mock) => SubmissionTicket(mock.last_ticket),
            DeviceBackend::BareMetal(_) => SubmissionTicket(state.last_ticket),
        };
        let alloc_stats = state.allocator.stats();
        let dedicated_bytes = state.allocator.dedicated_bytes();
        let chunk_bytes = alloc_stats
            .total_allocated_bytes
            .saturating_sub(dedicated_bytes);
        let pending = state.buffers.retired_count()
            + state.shaders.retired_count()
            + state.layouts.retired_count()
            + state.bind_groups.retired_count()
            + state.bindless_tables.retired_count()
            + state.pipelines.retired_count()
            + state.render_pipelines.retired_count()
            + state.pipeline_caches.retired_count()
            + state.textures.retired_count()
            + state.texture_views.retired_count()
            + state.samplers.retired_count()
            + state.queries.retired_count()
            + state.retired_swapchains.len();
        Ok(DeviceResourceStats {
            live_buffers: state.buffers.live_count(),
            live_textures: state.textures.live_count(),
            live_texture_views: state.texture_views.live_count(),
            live_samplers: state.samplers.live_count(),
            live_bind_groups: state.bind_groups.live_count(),
            live_bindless_tables: state.bindless_tables.live_count(),
            live_pipelines: state
                .pipelines
                .live_count()
                .saturating_add(state.render_pipelines.live_count()),
            live_pipeline_caches: state.pipeline_caches.live_count(),
            live_swapchains: state.swapchains.live_count(),
            allocated_chunk_bytes: chunk_bytes,
            used_suballocated_bytes: alloc_stats.used_bytes.saturating_sub(dedicated_bytes),
            dedicated_allocation_bytes: dedicated_bytes,
            staging_pool_bytes: state.staging_pool.total_bytes(),
            pending_deferred_destroys: pending,
            completed_ticket,
            last_submitted_ticket: SubmissionTicket(state.last_ticket),
        })
    }

    /// `MockBackend` で記録された直接／間接ディスパッチ回数を返します。
    pub fn mock_dispatch_counts(&self) -> Option<(u64, u64)> {
        let state = self.state.lock();
        match &state.backend {
            DeviceBackend::Mock(mock) => Some((mock.dispatch_count, mock.indirect_dispatch_count)),
            _ => None,
        }
    }

    /// `MockBackend` で記録された Graphics / Texture 統計カウンタを返します。
    pub fn mock_render_stats(&self) -> Option<MockRenderStats> {
        let state = self.state.lock();
        mock_stats_of(&state)
    }
}

pub(crate) fn mark_cb_resources_used(
    state: &mut DeviceState,
    cmd_buf: &CommandBuffer,
    extra_views: &[TextureViewId],
    ticket: SubmissionTicket,
) {
    for b in &cmd_buf.referenced_buffers {
        let _ = state
            .buffers
            .mark_used(b.index, b.generation, b.device_id, ticket);
    }
    for bg in &cmd_buf.referenced_bind_groups {
        let _ = state
            .bind_groups
            .mark_used(bg.index, bg.generation, bg.device_id, ticket);
        let vids = state
            .bind_groups
            .get(bg.index, bg.generation, bg.device_id)
            .map(|r| r.referenced_views.clone())
            .unwrap_or_default();
        for vid in vids {
            let _ = state
                .texture_views
                .mark_used(vid.index, vid.generation, vid.device_id, ticket);
            mark_view_parent_used(state, vid, ticket);
        }
    }
    for tid in &cmd_buf.referenced_bindless_tables {
        let refs = if let Ok(bt) =
            state
                .bindless_tables
                .get_mut(tid.index, tid.generation, tid.device_id)
        {
            if ticket > bt.last_submitted_ticket {
                bt.last_submitted_ticket = ticket;
            }
            bt.all_live_refs()
        } else {
            Vec::new()
        };
        let _ = state
            .bindless_tables
            .mark_used(tid.index, tid.generation, tid.device_id, ticket);
        for r in refs {
            crate::bindless::propagate_slot_ref_ticket(state, r, ticket);
        }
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
    for rp in &cmd_buf.referenced_render_pipelines {
        let _ = state
            .render_pipelines
            .mark_used(rp.index, rp.generation, rp.device_id, ticket);
    }
    for t in &cmd_buf.referenced_textures {
        let _ = state
            .textures
            .mark_used(t.index, t.generation, t.device_id, ticket);
        mark_image_core_used(state, *t, ticket);
    }
    for v in cmd_buf
        .referenced_texture_views
        .iter()
        .chain(extra_views.iter())
    {
        let _ = state
            .texture_views
            .mark_used(v.index, v.generation, v.device_id, ticket);
        mark_view_parent_used(state, *v, ticket);
    }
    for q in &cmd_buf.referenced_queries {
        let _ = state
            .queries
            .mark_used(q.index, q.generation, q.device_id, ticket);
    }
}

pub(crate) fn mark_image_core_used(
    state: &mut DeviceState,
    tex_id: crate::handle::TextureId,
    ticket: SubmissionTicket,
) {
    if let Ok(t) = state
        .textures
        .get(tex_id.index, tex_id.generation, tex_id.device_id)
    {
        let uid = t.uid;
        if let Some(c) = state.image_cores.iter_mut().find(|c| c.uid == uid)
            && ticket > c.last_ticket
        {
            c.last_ticket = ticket;
        }
    }
}

pub(crate) fn mark_view_parent_used(
    state: &mut DeviceState,
    view_id: TextureViewId,
    ticket: SubmissionTicket,
) {
    if let Ok(v) = state
        .texture_views
        .get(view_id.index, view_id.generation, view_id.device_id)
    {
        let uid = v.parent_uid;
        if let Some(c) = state.image_cores.iter_mut().find(|c| c.uid == uid)
            && ticket > c.last_ticket
        {
            c.last_ticket = ticket;
        }
    }
}

pub(crate) fn mock_stats_of(state: &DeviceState) -> Option<MockRenderStats> {
    match &state.backend {
        DeviceBackend::Mock(mock) => Some(mock.render_stats),
        _ => None,
    }
}
