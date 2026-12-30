use crate::command::{CommandEncoder, RecordedCommand};
use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::{BindGroupId, BufferId, RenderPipelineId};
use crate::render_types::{IndexFormat, RenderPassDescriptor, ScissorRect, Viewport};
use crate::texture::{BufferTextureCopyRegion, TextureBarrier, TextureCopyRegion, TextureLayout};
use crate::types::ShaderStage;

impl CommandEncoder {
    /// テクスチャ明示レイアウト遷移バリア（Synchronization2）を記録します。
    pub fn try_texture_barrier(&mut self, barriers: &[TextureBarrier]) -> GpuResult<()> {
        self.ensure_outside_render_pass()?;
        for b in barriers {
            if b.new_layout == TextureLayout::Undefined {
                return Err(GpuError::new(
                    GpuErrorKind::InvalidDescriptor,
                    "バリア遷移先に TextureLayout::Undefined は指定できません",
                ));
            }
            self.referenced_textures.push(b.texture);
        }
        self.commands.push(RecordedCommand::TextureBarriers {
            barriers: barriers.to_vec(),
        });
        Ok(())
    }

    /// Buffer から Texture への部分矩形・行ストライド付きコピーを記録します。
    pub fn try_copy_buffer_to_texture(
        &mut self,
        src: BufferId,
        dst: TextureIdAlias,
        regions: &[BufferTextureCopyRegion],
    ) -> GpuResult<()> {
        self.ensure_outside_render_pass()?;
        if regions.is_empty() {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "コピーリージョンが空です",
            ));
        }
        self.referenced_buffers.push(src);
        self.referenced_textures.push(dst);
        self.commands.push(RecordedCommand::CopyBufferToTexture {
            src,
            dst,
            regions: regions.to_vec(),
        });
        Ok(())
    }

    /// Texture から Buffer への部分矩形・行ストライド付きコピーを記録します。
    pub fn try_copy_texture_to_buffer(
        &mut self,
        src: TextureIdAlias,
        dst: BufferId,
        regions: &[BufferTextureCopyRegion],
    ) -> GpuResult<()> {
        self.ensure_outside_render_pass()?;
        if regions.is_empty() {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "コピーリージョンが空です",
            ));
        }
        self.referenced_textures.push(src);
        self.referenced_buffers.push(dst);
        self.commands.push(RecordedCommand::CopyTextureToBuffer {
            src,
            dst,
            regions: regions.to_vec(),
        });
        Ok(())
    }

    /// Texture 間のコピーを記録します。
    pub fn try_copy_texture_to_texture(
        &mut self,
        src: TextureIdAlias,
        dst: TextureIdAlias,
        regions: &[TextureCopyRegion],
    ) -> GpuResult<()> {
        self.ensure_outside_render_pass()?;
        if regions.is_empty() {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "コピーリージョンが空です",
            ));
        }
        self.referenced_textures.push(src);
        self.referenced_textures.push(dst);
        self.commands.push(RecordedCommand::CopyTextureToTexture {
            src,
            dst,
            regions: regions.to_vec(),
        });
        Ok(())
    }

    /// Dynamic Rendering パスを開始します。
    pub fn try_begin_render_pass(&mut self, desc: &RenderPassDescriptor<'_>) -> GpuResult<()> {
        self.ensure_outside_render_pass()?;
        if desc.render_area.width == 0 || desc.render_area.height == 0 {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "render_area の幅・高さは 1 以上である必要があります",
            ));
        }
        if desc.color_attachments.len() > 8 {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "カラーアタッチメント数は最大 8 枚です",
            ));
        }
        for c in desc.color_attachments {
            self.referenced_texture_views.push(c.view);
        }
        if let Some(d) = desc.depth_stencil_attachment {
            self.referenced_texture_views.push(d.view);
        }
        self.in_render_pass = true;
        self.bound_render_pipeline = None;
        self.has_index_buffer = false;
        self.commands.push(RecordedCommand::BeginRenderPass {
            color_attachments: desc.color_attachments.to_vec(),
            depth_stencil_attachment: desc.depth_stencil_attachment,
            render_area: desc.render_area,
        });
        Ok(())
    }

    /// Dynamic Rendering パスを終了します。
    pub fn try_end_render_pass(&mut self) -> GpuResult<()> {
        self.ensure_inside_render_pass()?;
        self.in_render_pass = false;
        self.bound_render_pipeline = None;
        self.has_index_buffer = false;
        self.commands.push(RecordedCommand::EndRenderPass);
        Ok(())
    }

    /// Render パイプラインをバインドします。
    pub fn try_set_render_pipeline(&mut self, pipeline: RenderPipelineId) -> GpuResult<()> {
        self.ensure_inside_render_pass()?;
        self.bound_render_pipeline = Some(pipeline);
        self.referenced_render_pipelines.push(pipeline);
        self.commands
            .push(RecordedCommand::BindRenderPipeline { pipeline });
        Ok(())
    }

    /// Render パス内または Compute でバインドグループを設定します。
    pub fn try_set_bind_group(&mut self, set_index: u32, bind_group: BindGroupId) -> GpuResult<()> {
        self.try_bind_group(set_index, bind_group)
    }

    /// Render パス内または Compute で Push Constants を設定します。
    pub fn try_set_push_constants(
        &mut self,
        stages: ShaderStage,
        offset: u32,
        data: &[u8],
    ) -> GpuResult<()> {
        self.try_push_constants(stages, offset, data)
    }

    /// Dynamic Viewport を設定します。
    pub fn try_set_viewport(&mut self, viewport: Viewport) -> GpuResult<()> {
        self.ensure_inside_render_pass()?;
        self.commands.push(RecordedCommand::SetViewport(viewport));
        Ok(())
    }

    /// Dynamic Scissor 矩形を設定します。
    pub fn try_set_scissor(&mut self, scissor: ScissorRect) -> GpuResult<()> {
        self.ensure_inside_render_pass()?;
        self.commands.push(RecordedCommand::SetScissor(scissor));
        Ok(())
    }

    /// Dynamic Blend 定数を設定します。
    pub fn try_set_blend_constants(&mut self, constants: [f32; 4]) -> GpuResult<()> {
        self.ensure_inside_render_pass()?;
        self.commands
            .push(RecordedCommand::SetBlendConstants(constants));
        Ok(())
    }

    /// Dynamic Stencil 参照値を設定します。
    pub fn try_set_stencil_reference(&mut self, reference: u32) -> GpuResult<()> {
        self.ensure_inside_render_pass()?;
        self.commands
            .push(RecordedCommand::SetStencilReference(reference));
        Ok(())
    }

    /// 頂点バッファをバインドします。
    pub fn try_set_vertex_buffer(
        &mut self,
        slot: u32,
        buffer: BufferId,
        offset: u64,
    ) -> GpuResult<()> {
        self.ensure_inside_render_pass()?;
        self.referenced_buffers.push(buffer);
        self.commands.push(RecordedCommand::BindVertexBuffer {
            slot,
            buffer,
            offset,
        });
        Ok(())
    }

    /// インデックスバッファをバインドします。
    pub fn try_set_index_buffer(
        &mut self,
        buffer: BufferId,
        offset: u64,
        format: IndexFormat,
    ) -> GpuResult<()> {
        self.ensure_inside_render_pass()?;
        self.has_index_buffer = true;
        self.referenced_buffers.push(buffer);
        self.commands.push(RecordedCommand::BindIndexBuffer {
            buffer,
            offset,
            format,
        });
        Ok(())
    }

    fn ensure_draw_ready(&self, needs_index: bool) -> GpuResult<()> {
        self.ensure_inside_render_pass()?;
        if self.bound_render_pipeline.is_none() {
            return Err(GpuError::new(
                GpuErrorKind::InvalidCommandState,
                "Draw 前に Render パイプラインをバインドしてください",
            ));
        }
        if needs_index && !self.has_index_buffer {
            return Err(GpuError::new(
                GpuErrorKind::InvalidCommandState,
                "Index 描画前に Index バッファをバインドしてください",
            ));
        }
        Ok(())
    }

    /// 非インデックス直接描画を記録します。
    pub fn try_draw(
        &mut self,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> GpuResult<()> {
        self.ensure_draw_ready(false)?;
        self.commands.push(RecordedCommand::Draw {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        });
        Ok(())
    }

    /// インデックス直接描画を記録します。
    pub fn try_draw_indexed(
        &mut self,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) -> GpuResult<()> {
        self.ensure_draw_ready(true)?;
        self.commands.push(RecordedCommand::DrawIndexed {
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        });
        Ok(())
    }

    /// 間接描画（`DrawIndirectArgs`）を記録します。
    pub fn try_draw_indirect(
        &mut self,
        buffer: BufferId,
        offset: u64,
        draw_count: u32,
        stride: u32,
    ) -> GpuResult<()> {
        self.ensure_draw_ready(false)?;
        if offset % 4 != 0 || stride % 4 != 0 || stride < 16 {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "DrawIndirect の offset/stride は 4 の倍数かつ stride >= 16 が必須です",
            ));
        }
        self.referenced_buffers.push(buffer);
        self.commands.push(RecordedCommand::DrawIndirect {
            buffer,
            offset,
            draw_count,
            stride,
        });
        Ok(())
    }

    /// インデックス間接描画（`DrawIndexedIndirectArgs`）を記録します。
    pub fn try_draw_indexed_indirect(
        &mut self,
        buffer: BufferId,
        offset: u64,
        draw_count: u32,
        stride: u32,
    ) -> GpuResult<()> {
        self.ensure_draw_ready(true)?;
        if offset % 4 != 0 || stride % 4 != 0 || stride < 20 {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "DrawIndexedIndirect の offset/stride は 4 の倍数かつ stride >= 20 が必須です",
            ));
        }
        self.referenced_buffers.push(buffer);
        self.commands.push(RecordedCommand::DrawIndexedIndirect {
            buffer,
            offset,
            draw_count,
            stride,
        });
        Ok(())
    }

    /// カウントバッファ付き間接描画を記録します。
    pub fn try_draw_indirect_count(
        &mut self,
        buffer: BufferId,
        offset: u64,
        count_buffer: BufferId,
        count_offset: u64,
        max_draw_count: u32,
        stride: u32,
    ) -> GpuResult<()> {
        self.ensure_draw_ready(false)?;
        if offset % 4 != 0 || count_offset % 4 != 0 || stride % 4 != 0 || stride < 16 {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "DrawIndirectCount の整列または stride 条件違反です",
            ));
        }
        self.referenced_buffers.push(buffer);
        self.referenced_buffers.push(count_buffer);
        self.commands.push(RecordedCommand::DrawIndirectCount {
            buffer,
            offset,
            count_buffer,
            count_offset,
            max_draw_count,
            stride,
        });
        Ok(())
    }

    /// カウントバッファ付きインデックス間接描画を記録します。
    pub fn try_draw_indexed_indirect_count(
        &mut self,
        buffer: BufferId,
        offset: u64,
        count_buffer: BufferId,
        count_offset: u64,
        max_draw_count: u32,
        stride: u32,
    ) -> GpuResult<()> {
        self.ensure_draw_ready(true)?;
        if offset % 4 != 0 || count_offset % 4 != 0 || stride % 4 != 0 || stride < 20 {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "DrawIndexedIndirectCount の整列または stride 条件違反です",
            ));
        }
        self.referenced_buffers.push(buffer);
        self.referenced_buffers.push(count_buffer);
        self.commands
            .push(RecordedCommand::DrawIndexedIndirectCount {
                buffer,
                offset,
                count_buffer,
                count_offset,
                max_draw_count,
                stride,
            });
        Ok(())
    }
}

type TextureIdAlias = crate::handle::TextureId;
