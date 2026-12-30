use alloc::vec::Vec;

use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::{
    BindGroupId, BindGroupLayoutId, BindlessTableId, BufferId, ComputePipelineId, QueryPoolId,
    RenderPipelineId, TextureId, TextureViewId,
};
use crate::render_types::{
    ColorAttachment, DepthStencilAttachment, IndexFormat, RenderArea, RenderPassDescriptor,
    ScissorRect, Viewport,
};
use crate::texture::{BufferTextureCopyRegion, TextureBarrier, TextureCopyRegion};
use crate::types::{AccessFlags, PipelineStage, ShaderStage, TimestampStage};

/// 検証済みの記録済みコマンド種別（Safe ハンドル保持）です。
#[derive(Clone, Debug)]
pub(crate) enum RecordedCommand {
    BindComputePipeline {
        pipeline: ComputePipelineId,
    },
    BindGroup {
        pipeline_layout_owner: ComputePipelineId,
        set_index: u32,
        bind_group: BindGroupId,
    },
    BindComputeBindless {
        pipeline_layout_owner: ComputePipelineId,
        set_index: u32,
        table: BindlessTableId,
    },
    BindRenderBindless {
        pipeline_layout_owner: RenderPipelineId,
        set_index: u32,
        table: BindlessTableId,
    },
    PushConstants {
        pipeline_layout_owner: ComputePipelineId,
        stages: ShaderStage,
        offset: u32,
        data: Vec<u8>,
    },
    Dispatch {
        x: u32,
        y: u32,
        z: u32,
    },
    DispatchIndirect {
        buffer: BufferId,
        offset: u64,
    },
    CopyBuffer {
        src: BufferId,
        src_offset: u64,
        dst: BufferId,
        dst_offset: u64,
        size: u64,
    },
    FillBuffer {
        buffer: BufferId,
        offset: u64,
        size: u64,
        value: u32,
    },
    MemoryBarrier {
        src_stage: PipelineStage,
        src_access: AccessFlags,
        dst_stage: PipelineStage,
        dst_access: AccessFlags,
    },
    BufferBarrier {
        src_stage: PipelineStage,
        src_access: AccessFlags,
        dst_stage: PipelineStage,
        dst_access: AccessFlags,
        buffer: BufferId,
        offset: u64,
        size: u64,
    },
    ResetQueryPool {
        pool: QueryPoolId,
        first_query: u32,
        query_count: u32,
    },
    WriteTimestamp {
        pool: QueryPoolId,
        stage: TimestampStage,
        query: u32,
    },
    TextureBarriers {
        barriers: Vec<TextureBarrier>,
    },
    CopyBufferToTexture {
        src: BufferId,
        dst: TextureId,
        regions: Vec<BufferTextureCopyRegion>,
    },
    CopyTextureToBuffer {
        src: TextureId,
        dst: BufferId,
        regions: Vec<BufferTextureCopyRegion>,
    },
    CopyTextureToTexture {
        src: TextureId,
        dst: TextureId,
        regions: Vec<TextureCopyRegion>,
    },
    BeginRenderPass {
        color_attachments: Vec<ColorAttachment>,
        depth_stencil_attachment: Option<DepthStencilAttachment>,
        render_area: RenderArea,
    },
    EndRenderPass,
    BindRenderPipeline {
        pipeline: RenderPipelineId,
    },
    BindRenderGroup {
        pipeline_layout_owner: RenderPipelineId,
        set_index: u32,
        bind_group: BindGroupId,
    },
    RenderPushConstants {
        pipeline_layout_owner: RenderPipelineId,
        stages: ShaderStage,
        offset: u32,
        data: Vec<u8>,
    },
    SetViewport(Viewport),
    SetScissor(ScissorRect),
    SetBlendConstants([f32; 4]),
    SetStencilReference(u32),
    BindVertexBuffer {
        slot: u32,
        buffer: BufferId,
        offset: u64,
    },
    BindIndexBuffer {
        buffer: BufferId,
        offset: u64,
        format: IndexFormat,
    },
    Draw {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
    DrawIndirect {
        buffer: BufferId,
        offset: u64,
        draw_count: u32,
        stride: u32,
    },
    DrawIndexedIndirect {
        buffer: BufferId,
        offset: u64,
        draw_count: u32,
        stride: u32,
    },
    DrawIndirectCount {
        buffer: BufferId,
        offset: u64,
        count_buffer: BufferId,
        count_offset: u64,
        max_draw_count: u32,
        stride: u32,
    },
    DrawIndexedIndirectCount {
        buffer: BufferId,
        offset: u64,
        count_buffer: BufferId,
        count_offset: u64,
        max_draw_count: u32,
        stride: u32,
    },
}

/// 記録完了済みコマンドバッファです。
pub struct CommandBuffer {
    pub(crate) commands: Vec<RecordedCommand>,
    pub(crate) referenced_buffers: Vec<BufferId>,
    pub(crate) referenced_bind_groups: Vec<BindGroupId>,
    pub(crate) referenced_bindless_tables: Vec<BindlessTableId>,
    pub(crate) referenced_layouts: Vec<BindGroupLayoutId>,
    pub(crate) referenced_pipelines: Vec<ComputePipelineId>,
    pub(crate) referenced_render_pipelines: Vec<RenderPipelineId>,
    pub(crate) referenced_textures: Vec<TextureId>,
    pub(crate) referenced_texture_views: Vec<TextureViewId>,
    pub(crate) referenced_queries: Vec<QueryPoolId>,
}

/// Compute / Transfer / Dynamic Rendering コマンド記録器です。
pub struct CommandEncoder {
    pub(crate) finished: bool,
    pub(crate) in_render_pass: bool,
    pub(crate) bound_pipeline: Option<ComputePipelineId>,
    pub(crate) bound_render_pipeline: Option<RenderPipelineId>,
    pub(crate) has_index_buffer: bool,
    pub(crate) commands: Vec<RecordedCommand>,
    pub(crate) referenced_buffers: Vec<BufferId>,
    pub(crate) referenced_bind_groups: Vec<BindGroupId>,
    pub(crate) referenced_bindless_tables: Vec<BindlessTableId>,
    pub(crate) referenced_layouts: Vec<BindGroupLayoutId>,
    pub(crate) referenced_pipelines: Vec<ComputePipelineId>,
    pub(crate) referenced_render_pipelines: Vec<RenderPipelineId>,
    pub(crate) referenced_textures: Vec<TextureId>,
    pub(crate) referenced_texture_views: Vec<TextureViewId>,
    pub(crate) referenced_queries: Vec<QueryPoolId>,
}

impl Default for CommandEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl CommandEncoder {
    /// 新しいコマンドエンコーダを作成します。
    pub const fn new() -> Self {
        Self {
            finished: false,
            in_render_pass: false,
            bound_pipeline: None,
            bound_render_pipeline: None,
            has_index_buffer: false,
            commands: Vec::new(),
            referenced_buffers: Vec::new(),
            referenced_bind_groups: Vec::new(),
            referenced_bindless_tables: Vec::new(),
            referenced_layouts: Vec::new(),
            referenced_pipelines: Vec::new(),
            referenced_render_pipelines: Vec::new(),
            referenced_textures: Vec::new(),
            referenced_texture_views: Vec::new(),
            referenced_queries: Vec::new(),
        }
    }

    pub(crate) fn ensure_recording(&self) -> GpuResult<()> {
        if self.finished {
            return Err(GpuError::new(
                GpuErrorKind::InvalidCommandState,
                "すでに終了したコマンドエンコーダです",
            ));
        }
        Ok(())
    }

    pub(crate) fn ensure_outside_render_pass(&self) -> GpuResult<()> {
        self.ensure_recording()?;
        if self.in_render_pass {
            return Err(GpuError::new(
                GpuErrorKind::InvalidCommandState,
                "Render パス内部ではこのコマンドを記録できません",
            ));
        }
        Ok(())
    }

    pub(crate) fn ensure_inside_render_pass(&self) -> GpuResult<()> {
        self.ensure_recording()?;
        if !self.in_render_pass {
            return Err(GpuError::new(
                GpuErrorKind::InvalidCommandState,
                "このコマンドは Render パス内部でのみ記録できます",
            ));
        }
        Ok(())
    }

    /// Compute パイプラインをバインドします。
    pub fn try_bind_compute_pipeline(&mut self, pipeline: ComputePipelineId) -> GpuResult<()> {
        self.ensure_outside_render_pass()?;
        self.bound_pipeline = Some(pipeline);
        self.referenced_pipelines.push(pipeline);
        self.commands
            .push(RecordedCommand::BindComputePipeline { pipeline });
        Ok(())
    }

    /// バインドグループをセットします（Compute / Render 両対応）。
    pub fn try_bind_group(&mut self, set_index: u32, bind_group: BindGroupId) -> GpuResult<()> {
        self.ensure_recording()?;
        if self.in_render_pass {
            let owner = self.bound_render_pipeline.ok_or_else(|| {
                GpuError::new(
                    GpuErrorKind::InvalidCommandState,
                    "バインドグループ設定前に Render パイプラインをバインドしてください",
                )
            })?;
            self.referenced_bind_groups.push(bind_group);
            self.commands.push(RecordedCommand::BindRenderGroup {
                pipeline_layout_owner: owner,
                set_index,
                bind_group,
            });
            return Ok(());
        }
        let owner = self.bound_pipeline.ok_or_else(|| {
            GpuError::new(
                GpuErrorKind::InvalidCommandState,
                "バインドグループ設定前に Compute パイプラインをバインドしてください",
            )
        })?;
        self.referenced_bind_groups.push(bind_group);
        self.commands.push(RecordedCommand::BindGroup {
            pipeline_layout_owner: owner,
            set_index,
            bind_group,
        });
        Ok(())
    }

    /// Push Constants バイト列を記録します（Compute / Render 両対応）。
    pub fn try_push_constants(
        &mut self,
        stages: ShaderStage,
        offset: u32,
        data: &[u8],
    ) -> GpuResult<()> {
        self.ensure_recording()?;
        if self.in_render_pass {
            let owner = self.bound_render_pipeline.ok_or_else(|| {
                GpuError::new(
                    GpuErrorKind::InvalidCommandState,
                    "Push Constants 設定前に Render パイプラインをバインドしてください",
                )
            })?;
            self.commands.push(RecordedCommand::RenderPushConstants {
                pipeline_layout_owner: owner,
                stages,
                offset,
                data: data.to_vec(),
            });
            return Ok(());
        }
        let owner = self.bound_pipeline.ok_or_else(|| {
            GpuError::new(
                GpuErrorKind::InvalidCommandState,
                "Push Constants 設定前に Compute パイプラインをバインドしてください",
            )
        })?;
        self.commands.push(RecordedCommand::PushConstants {
            pipeline_layout_owner: owner,
            stages,
            offset,
            data: data.to_vec(),
        });
        Ok(())
    }

    /// Compute ワークグループを直接起動します。
    pub fn try_dispatch(&mut self, x: u32, y: u32, z: u32) -> GpuResult<()> {
        self.ensure_outside_render_pass()?;
        if self.bound_pipeline.is_none() {
            return Err(GpuError::new(
                GpuErrorKind::InvalidCommandState,
                "Dispatch 前に Compute パイプラインをバインドしてください",
            ));
        }
        self.commands.push(RecordedCommand::Dispatch { x, y, z });
        Ok(())
    }

    /// GPU バッファ上の `(x, y, z)` 引数を使って Compute を間接起動します。
    pub fn try_dispatch_indirect(&mut self, buffer: BufferId, offset: u64) -> GpuResult<()> {
        self.ensure_outside_render_pass()?;
        if self.bound_pipeline.is_none() {
            return Err(GpuError::new(
                GpuErrorKind::InvalidCommandState,
                "DispatchIndirect 前に Compute パイプラインをバインドしてください",
            ));
        }
        self.referenced_buffers.push(buffer);
        self.commands
            .push(RecordedCommand::DispatchIndirect { buffer, offset });
        Ok(())
    }

    /// バッファ間コピーを記録します。
    pub fn try_copy_buffer_to_buffer(
        &mut self,
        src: BufferId,
        src_offset: u64,
        dst: BufferId,
        dst_offset: u64,
        size: u64,
    ) -> GpuResult<()> {
        self.ensure_outside_render_pass()?;
        self.referenced_buffers.push(src);
        self.referenced_buffers.push(dst);
        self.commands.push(RecordedCommand::CopyBuffer {
            src,
            src_offset,
            dst,
            dst_offset,
            size,
        });
        Ok(())
    }

    /// バッファ領域を 32-bit 定数パターンで埋めます。
    pub fn try_fill_buffer(
        &mut self,
        buffer: BufferId,
        offset: u64,
        size: u64,
        value: u32,
    ) -> GpuResult<()> {
        self.ensure_outside_render_pass()?;
        self.referenced_buffers.push(buffer);
        self.commands.push(RecordedCommand::FillBuffer {
            buffer,
            offset,
            size,
            value,
        });
        Ok(())
    }

    /// グローバル Synchronization2 メモリバリアを発行します。
    pub fn try_memory_barrier(
        &mut self,
        src_stage: PipelineStage,
        src_access: AccessFlags,
        dst_stage: PipelineStage,
        dst_access: AccessFlags,
    ) -> GpuResult<()> {
        self.ensure_outside_render_pass()?;
        self.commands.push(RecordedCommand::MemoryBarrier {
            src_stage,
            src_access,
            dst_stage,
            dst_access,
        });
        Ok(())
    }

    /// バッファ固有の Synchronization2 バリアを発行します。
    #[allow(clippy::too_many_arguments)]
    pub fn try_buffer_barrier(
        &mut self,
        src_stage: PipelineStage,
        src_access: AccessFlags,
        dst_stage: PipelineStage,
        dst_access: AccessFlags,
        buffer: BufferId,
        offset: u64,
        size: u64,
    ) -> GpuResult<()> {
        self.ensure_outside_render_pass()?;
        self.referenced_buffers.push(buffer);
        self.commands.push(RecordedCommand::BufferBarrier {
            src_stage,
            src_access,
            dst_stage,
            dst_access,
            buffer,
            offset,
            size,
        });
        Ok(())
    }

    /// クエリプール範囲をリセットします。
    pub fn try_reset_query_pool(
        &mut self,
        pool: QueryPoolId,
        first_query: u32,
        query_count: u32,
    ) -> GpuResult<()> {
        self.ensure_outside_render_pass()?;
        self.referenced_queries.push(pool);
        self.commands.push(RecordedCommand::ResetQueryPool {
            pool,
            first_query,
            query_count,
        });
        Ok(())
    }

    /// タイムスタンプをクエリプールへ記録します。
    pub fn try_write_timestamp(
        &mut self,
        pool: QueryPoolId,
        stage: TimestampStage,
        query: u32,
    ) -> GpuResult<()> {
        self.ensure_recording()?;
        self.referenced_queries.push(pool);
        self.commands
            .push(RecordedCommand::WriteTimestamp { pool, stage, query });
        Ok(())
    }

    /// 記録を終了し、提出可能な `CommandBuffer` を返します。
    pub fn try_finish(mut self) -> GpuResult<CommandBuffer> {
        self.ensure_outside_render_pass()?;
        self.finished = true;
        let _ = RenderPassDescriptor {
            color_attachments: &[],
            depth_stencil_attachment: None,
            render_area: RenderArea::default(),
        };
        Ok(CommandBuffer {
            commands: self.commands,
            referenced_buffers: self.referenced_buffers,
            referenced_bind_groups: self.referenced_bind_groups,
            referenced_bindless_tables: self.referenced_bindless_tables,
            referenced_layouts: self.referenced_layouts,
            referenced_pipelines: self.referenced_pipelines,
            referenced_render_pipelines: self.referenced_render_pipelines,
            referenced_textures: self.referenced_textures,
            referenced_texture_views: self.referenced_texture_views,
            referenced_queries: self.referenced_queries,
        })
    }
}
