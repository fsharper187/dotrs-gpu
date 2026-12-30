use alloc::vec::Vec;

use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::{BindGroupId, BindGroupLayoutId, BufferId, ComputePipelineId, QueryPoolId};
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
}

/// 記録完了済みコマンドバッファです。
pub struct CommandBuffer {
    pub(crate) commands: Vec<RecordedCommand>,
    pub(crate) referenced_buffers: Vec<BufferId>,
    pub(crate) referenced_bind_groups: Vec<BindGroupId>,
    pub(crate) referenced_layouts: Vec<BindGroupLayoutId>,
    pub(crate) referenced_pipelines: Vec<ComputePipelineId>,
    pub(crate) referenced_queries: Vec<QueryPoolId>,
}

/// Compute / Transfer コマンド記録器です。
pub struct CommandEncoder {
    finished: bool,
    bound_pipeline: Option<ComputePipelineId>,
    commands: Vec<RecordedCommand>,
    referenced_buffers: Vec<BufferId>,
    referenced_bind_groups: Vec<BindGroupId>,
    referenced_layouts: Vec<BindGroupLayoutId>,
    referenced_pipelines: Vec<ComputePipelineId>,
    referenced_queries: Vec<QueryPoolId>,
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
            bound_pipeline: None,
            commands: Vec::new(),
            referenced_buffers: Vec::new(),
            referenced_bind_groups: Vec::new(),
            referenced_layouts: Vec::new(),
            referenced_pipelines: Vec::new(),
            referenced_queries: Vec::new(),
        }
    }

    fn ensure_recording(&self) -> GpuResult<()> {
        if self.finished {
            return Err(GpuError::new(
                GpuErrorKind::InvalidCommandState,
                "すでに終了したコマンドエンコーダです",
            ));
        }
        Ok(())
    }

    /// Compute パイプラインをバインドします。
    pub fn try_bind_compute_pipeline(&mut self, pipeline: ComputePipelineId) -> GpuResult<()> {
        self.ensure_recording()?;
        self.bound_pipeline = Some(pipeline);
        self.referenced_pipelines.push(pipeline);
        self.commands
            .push(RecordedCommand::BindComputePipeline { pipeline });
        Ok(())
    }

    /// バインドグループをセットします（事前にパイプラインバインド必須）。
    pub fn try_bind_group(&mut self, set_index: u32, bind_group: BindGroupId) -> GpuResult<()> {
        self.ensure_recording()?;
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

    /// Push Constants バイト列を記録します（4 バイト倍数推奨）。
    pub fn try_push_constants(
        &mut self,
        stages: ShaderStage,
        offset: u32,
        data: &[u8],
    ) -> GpuResult<()> {
        self.ensure_recording()?;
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
        self.ensure_recording()?;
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
        self.ensure_recording()?;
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
        self.ensure_recording()?;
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
        self.ensure_recording()?;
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
        self.ensure_recording()?;
        self.commands.push(RecordedCommand::MemoryBarrier {
            src_stage,
            src_access,
            dst_stage,
            dst_access,
        });
        Ok(())
    }

    /// バッファ固有の Synchronization2 バリアを発行します。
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
        self.ensure_recording()?;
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
        self.ensure_recording()?;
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
        self.ensure_recording()?;
        self.finished = true;
        Ok(CommandBuffer {
            commands: self.commands,
            referenced_buffers: self.referenced_buffers,
            referenced_bind_groups: self.referenced_bind_groups,
            referenced_layouts: self.referenced_layouts,
            referenced_pipelines: self.referenced_pipelines,
            referenced_queries: self.referenced_queries,
        })
    }
}
