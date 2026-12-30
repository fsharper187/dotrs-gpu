use alloc::vec::Vec;

use dotrs_gpu_pal::{
    PalBufferImageCopy, PalCommand, PalImageAspect, PalImageBarrier, PalImageCopy, PalIndexType,
    PalRenderColorAttachment, PalRenderDepthStencilAttachment, PalRenderPassDesc,
};

use crate::command::RecordedCommand;
use crate::device::DeviceState;
use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::TextureViewId;
use crate::mock_gfx::MockRenderStats;
use crate::render_types::{IndexFormat, TextureFormat};
use crate::texture::{
    BufferTextureCopyRegion, TextureLayout, TextureUsage, layout_stage_access,
    validate_buffer_texture_copy,
};
use crate::types::BufferUsage;

fn encode_color_clear(fmt: TextureFormat, c: [f32; 4]) -> [u32; 4] {
    let [r, g, b, a] = c;
    if fmt.is_signed_integer() {
        [
            r as i32 as u32,
            g as i32 as u32,
            b as i32 as u32,
            a as i32 as u32,
        ]
    } else if fmt.is_integer() {
        [r as u32, g as u32, b as u32, a as u32]
    } else {
        [r.to_bits(), g.to_bits(), b.to_bits(), a.to_bits()]
    }
}

fn find_raw_image(state: &DeviceState, uid: u64) -> GpuResult<u64> {
    state
        .image_cores
        .iter()
        .find(|c| c.uid == uid)
        .map(|c| c.raw_image)
        .ok_or_else(|| GpuError::new(GpuErrorKind::InvalidHandle, "ImageCore が見つかりません"))
}

fn validate_indirect_buf(
    state: &DeviceState,
    buffer: crate::handle::BufferId,
    offset: u64,
    need_bytes: u64,
) -> GpuResult<u64> {
    let b = state
        .buffers
        .get(buffer.index, buffer.generation, buffer.device_id)?;
    if !b.usage.contains(BufferUsage::INDIRECT) {
        return Err(GpuError::new(
            GpuErrorKind::InvalidDescriptor,
            "間接描画バッファには BufferUsage::INDIRECT が必要です",
        ));
    }
    if offset % 4 != 0 {
        return Err(GpuError::new(
            GpuErrorKind::InvalidDescriptor,
            "間接描画オフセットは 4 バイト境界である必要があります",
        ));
    }
    let end = offset
        .checked_add(need_bytes)
        .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfBounds, "Indirect 範囲が溢れました"))?;
    if end > b.size {
        return Err(GpuError::new(
            GpuErrorKind::OutOfBounds,
            "間接描画引数がバッファサイズを超過しています",
        ));
    }
    Ok(b.raw)
}

pub(crate) fn translate_gfx_command(
    state: &mut DeviceState,
    cmd: &RecordedCommand,
    pal_cmds: &mut Vec<PalCommand>,
    extra_views: &mut Vec<TextureViewId>,
    draw_indirect_count_supported: bool,
) -> GpuResult<bool> {
    match cmd {
        RecordedCommand::TextureBarriers { barriers } => {
            let mut out = Vec::with_capacity(barriers.len());
            for b in barriers {
                let (uid, tex_desc) = {
                    let t = state.textures.get(
                        b.texture.index,
                        b.texture.generation,
                        b.texture.device_id,
                    )?;
                    (t.uid, t.desc)
                };
                let mip_count = b
                    .mip_level_count
                    .unwrap_or_else(|| tex_desc.mip_level_count.saturating_sub(b.base_mip_level));
                let layer_count = b.array_layer_count.unwrap_or_else(|| {
                    tex_desc
                        .array_layer_count
                        .saturating_sub(b.base_array_layer)
                });
                let mip_end = b
                    .base_mip_level
                    .checked_add(mip_count)
                    .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfBounds, "Mip 範囲溢れ"))?;
                let layer_end = b
                    .base_array_layer
                    .checked_add(layer_count)
                    .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfBounds, "Layer 範囲溢れ"))?;
                if mip_count == 0
                    || mip_end > tex_desc.mip_level_count
                    || layer_count == 0
                    || layer_end > tex_desc.array_layer_count
                {
                    return Err(GpuError::new(
                        GpuErrorKind::OutOfBounds,
                        "TextureBarrier のサブリソース範囲が不正です",
                    ));
                }
                {
                    let t_mut = state.textures.get_mut(
                        b.texture.index,
                        b.texture.generation,
                        b.texture.device_id,
                    )?;
                    let mip_total = tex_desc.mip_level_count as usize;
                    for layer in b.base_array_layer..layer_end {
                        for mip in b.base_mip_level..mip_end {
                            let idx = (layer as usize)
                                .saturating_mul(mip_total)
                                .saturating_add(mip as usize);
                            let Some(slot) = t_mut.subresource_layouts.get(idx).copied() else {
                                return Err(GpuError::new(
                                    GpuErrorKind::OutOfBounds,
                                    "Texture サブリソースインデックスが範囲外です",
                                ));
                            };
                            if b.old_layout != TextureLayout::Undefined && slot != b.old_layout {
                                return Err(GpuError::new(
                                    GpuErrorKind::InvalidCommandState,
                                    "TextureBarrier の old_layout が現在のレイアウトと一致しません",
                                ));
                            }
                        }
                    }
                    for layer in b.base_array_layer..layer_end {
                        for mip in b.base_mip_level..mip_end {
                            let idx = (layer as usize)
                                .saturating_mul(mip_total)
                                .saturating_add(mip as usize);
                            if let Some(slot) = t_mut.subresource_layouts.get_mut(idx) {
                                *slot = b.new_layout;
                            }
                        }
                    }
                }
                let raw_img = find_raw_image(state, uid)?;
                let (src_stage, src_access) = layout_stage_access(b.old_layout, true);
                let (dst_stage, dst_access) = layout_stage_access(b.new_layout, false);
                let aspect =
                    crate::texture::TextureAspect::Auto.resolve_for_format(tex_desc.format);
                out.push(PalImageBarrier {
                    src_stage: src_stage.0,
                    src_access: src_access.0,
                    dst_stage: dst_stage.0,
                    dst_access: dst_access.0,
                    old_layout: b.old_layout.to_pal(),
                    new_layout: b.new_layout.to_pal(),
                    image: raw_img,
                    aspect,
                    base_mip_level: b.base_mip_level,
                    mip_level_count: mip_count,
                    base_array_layer: b.base_array_layer,
                    array_layer_count: layer_count,
                });
            }
            pal_cmds.push(PalCommand::ImageBarriers(out));
            Ok(true)
        }
        RecordedCommand::CopyBufferToTexture { src, dst, regions } => {
            let sb = state
                .buffers
                .get(src.index, src.generation, src.device_id)?;
            if !sb.usage.contains(BufferUsage::COPY_SRC) {
                return Err(GpuError::new(
                    GpuErrorKind::InvalidDescriptor,
                    "CopyBufferToTexture の転送元バッファに COPY_SRC が必要です",
                ));
            }
            let (s_raw, s_size) = (sb.raw, sb.size);
            let t = state
                .textures
                .get(dst.index, dst.generation, dst.device_id)?;
            if !t.desc.usage.contains(TextureUsage::COPY_DST) {
                return Err(GpuError::new(
                    GpuErrorKind::InvalidDescriptor,
                    "CopyBufferToTexture の転送先テクスチャに COPY_DST が必要です",
                ));
            }
            let (d_uid, d_desc) = (t.uid, t.desc);
            let d_raw = find_raw_image(state, d_uid)?;
            let pal_regs = build_buf_img_regions(d_desc, s_size, regions)?;
            let mut eff_layout = TextureLayout::TransferDst;
            for r in regions {
                for li in 0..r.layer_count {
                    let layer = r.base_array_layer.saturating_add(li);
                    let idx = (layer as usize)
                        .saturating_mul(d_desc.mip_level_count as usize)
                        .saturating_add(r.mip_level as usize);
                    let cur = t
                        .subresource_layouts
                        .get(idx)
                        .copied()
                        .unwrap_or(TextureLayout::Undefined);
                    if cur != TextureLayout::TransferDst && cur != TextureLayout::General {
                        return Err(GpuError::new(
                            GpuErrorKind::InvalidCommandState,
                            "CopyBufferToTexture の転送先レイアウトは TransferDst または General が必要です",
                        ));
                    }
                    eff_layout = cur;
                }
            }
            pal_cmds.push(PalCommand::CopyBufferToImage {
                src_buffer: s_raw,
                dst_image: d_raw,
                dst_layout: eff_layout.to_pal(),
                regions: pal_regs,
            });
            Ok(true)
        }
        RecordedCommand::CopyTextureToBuffer { src, dst, regions } => {
            let db = state
                .buffers
                .get(dst.index, dst.generation, dst.device_id)?;
            if !db.usage.contains(BufferUsage::COPY_DST) {
                return Err(GpuError::new(
                    GpuErrorKind::InvalidDescriptor,
                    "CopyTextureToBuffer の転送先バッファに COPY_DST が必要です",
                ));
            }
            let (d_raw, d_size) = (db.raw, db.size);
            let t = state
                .textures
                .get(src.index, src.generation, src.device_id)?;
            if !t.desc.usage.contains(TextureUsage::COPY_SRC) {
                return Err(GpuError::new(
                    GpuErrorKind::InvalidDescriptor,
                    "CopyTextureToBuffer の転送元テクスチャに COPY_SRC が必要です",
                ));
            }
            let (s_uid, s_desc) = (t.uid, t.desc);
            let s_raw = find_raw_image(state, s_uid)?;
            let pal_regs = build_buf_img_regions(s_desc, d_size, regions)?;
            let mut eff_layout = TextureLayout::TransferSrc;
            for r in regions {
                for li in 0..r.layer_count {
                    let layer = r.base_array_layer.saturating_add(li);
                    let idx = (layer as usize)
                        .saturating_mul(s_desc.mip_level_count as usize)
                        .saturating_add(r.mip_level as usize);
                    let cur = t
                        .subresource_layouts
                        .get(idx)
                        .copied()
                        .unwrap_or(TextureLayout::Undefined);
                    if cur != TextureLayout::TransferSrc && cur != TextureLayout::General {
                        return Err(GpuError::new(
                            GpuErrorKind::InvalidCommandState,
                            "CopyTextureToBuffer の転送元レイアウトは TransferSrc または General が必要です",
                        ));
                    }
                    eff_layout = cur;
                }
            }
            pal_cmds.push(PalCommand::CopyImageToBuffer {
                src_image: s_raw,
                src_layout: eff_layout.to_pal(),
                dst_buffer: d_raw,
                regions: pal_regs,
            });
            Ok(true)
        }
        RecordedCommand::CopyTextureToTexture { src, dst, regions } => {
            let st = state
                .textures
                .get(src.index, src.generation, src.device_id)?;
            let dt = state
                .textures
                .get(dst.index, dst.generation, dst.device_id)?;
            if !st.desc.usage.contains(TextureUsage::COPY_SRC)
                || !dt.desc.usage.contains(TextureUsage::COPY_DST)
            {
                return Err(GpuError::new(
                    GpuErrorKind::InvalidDescriptor,
                    "CopyTextureToTexture の COPY_SRC / COPY_DST 用途が不足しています",
                ));
            }
            let s_raw = find_raw_image(state, st.uid)?;
            let d_raw = find_raw_image(state, dt.uid)?;
            let s_fmt = st.desc.format;
            let d_fmt = dt.desc.format;
            let pal_regs: Vec<PalImageCopy> = regions
                .iter()
                .map(|r| PalImageCopy {
                    src_aspect: r.aspect.resolve_for_format(s_fmt),
                    src_mip_level: r.src_mip_level,
                    src_base_array_layer: r.src_base_array_layer,
                    src_layer_count: r.layer_count,
                    src_offset: [
                        r.src_offset.0 as i32,
                        r.src_offset.1 as i32,
                        r.src_offset.2 as i32,
                    ],
                    dst_aspect: r.aspect.resolve_for_format(d_fmt),
                    dst_mip_level: r.dst_mip_level,
                    dst_base_array_layer: r.dst_base_array_layer,
                    dst_layer_count: r.layer_count,
                    dst_offset: [
                        r.dst_offset.0 as i32,
                        r.dst_offset.1 as i32,
                        r.dst_offset.2 as i32,
                    ],
                    extent: [r.extent.0, r.extent.1, r.extent.2],
                })
                .collect();
            pal_cmds.push(PalCommand::CopyImageToImage {
                src_image: s_raw,
                src_layout: dotrs_gpu_pal::PalImageLayout::TransferSrc,
                dst_image: d_raw,
                dst_layout: dotrs_gpu_pal::PalImageLayout::TransferDst,
                regions: pal_regs,
            });
            Ok(true)
        }
        RecordedCommand::BeginRenderPass {
            color_attachments,
            depth_stencil_attachment,
            render_area,
        } => {
            let mut pal_colors = Vec::with_capacity(color_attachments.len());
            for c in color_attachments {
                let v =
                    state
                        .texture_views
                        .get(c.view.index, c.view.generation, c.view.device_id)?;
                let tex = state.textures.get(
                    v.parent_tex.index,
                    v.parent_tex.generation,
                    v.parent_tex.device_id,
                )?;
                if !tex.desc.usage.contains(TextureUsage::RENDER_ATTACHMENT) {
                    return Err(GpuError::new(
                        GpuErrorKind::InvalidDescriptor,
                        "カラーアタッチメントには RENDER_ATTACHMENT 用途が必要です",
                    ));
                }
                if v.resolved_format.is_depth_or_stencil() {
                    return Err(GpuError::new(
                        GpuErrorKind::InvalidDescriptor,
                        "Depth テクスチャはカラーアタッチメントに使用できません",
                    ));
                }
                if render_area.width > v.mip_width || render_area.height > v.mip_height {
                    return Err(GpuError::new(
                        GpuErrorKind::OutOfBounds,
                        "render_area がアタッチメント寸法を超過しています",
                    ));
                }
                let sub_idx = (v.base_layer as usize)
                    .saturating_mul(tex.desc.mip_level_count as usize)
                    .saturating_add(v.base_mip as usize);
                let cur_layout = tex
                    .subresource_layouts
                    .get(sub_idx)
                    .copied()
                    .unwrap_or(TextureLayout::Undefined);
                if cur_layout != TextureLayout::ColorAttachment
                    && cur_layout != TextureLayout::General
                {
                    return Err(GpuError::new(
                        GpuErrorKind::InvalidCommandState,
                        "カラーアタッチメントは ColorAttachment または General レイアウトが必要です",
                    ));
                }
                extra_views.push(c.view);
                pal_colors.push(PalRenderColorAttachment {
                    image_view: v.raw_view,
                    layout: cur_layout.to_pal(),
                    load_op: c.load_op.to_pal(),
                    store_op: c.store_op.to_pal(),
                    clear_raw: encode_color_clear(v.resolved_format, c.clear_color),
                });
            }
            let pal_depth = match depth_stencil_attachment {
                Some(d) => {
                    let v = state.texture_views.get(
                        d.view.index,
                        d.view.generation,
                        d.view.device_id,
                    )?;
                    let tex = state.textures.get(
                        v.parent_tex.index,
                        v.parent_tex.generation,
                        v.parent_tex.device_id,
                    )?;
                    if !tex.desc.usage.contains(TextureUsage::RENDER_ATTACHMENT)
                        || !v.resolved_format.is_depth_or_stencil()
                    {
                        return Err(GpuError::new(
                            GpuErrorKind::InvalidDescriptor,
                            "Depth アタッチメントには Depth/Stencil フォーマットと RENDER_ATTACHMENT が必要です",
                        ));
                    }
                    if render_area.width > v.mip_width || render_area.height > v.mip_height {
                        return Err(GpuError::new(
                            GpuErrorKind::OutOfBounds,
                            "render_area が Depth アタッチメント寸法を超過しています",
                        ));
                    }
                    let sub_idx = (v.base_layer as usize)
                        .saturating_mul(tex.desc.mip_level_count as usize)
                        .saturating_add(v.base_mip as usize);
                    let cur_layout = tex
                        .subresource_layouts
                        .get(sub_idx)
                        .copied()
                        .unwrap_or(TextureLayout::Undefined);
                    if cur_layout != TextureLayout::DepthStencilAttachment
                        && cur_layout != TextureLayout::DepthStencilReadOnly
                        && cur_layout != TextureLayout::General
                    {
                        return Err(GpuError::new(
                            GpuErrorKind::InvalidCommandState,
                            "Depth アタッチメントは DepthStencilAttachment / DepthStencilReadOnly / General レイアウトが必要です",
                        ));
                    }
                    extra_views.push(d.view);
                    let layout = cur_layout;
                    Some(PalRenderDepthStencilAttachment {
                        image_view: v.raw_view,
                        format: v.resolved_format.to_pal(),
                        layout: layout.to_pal(),
                        depth_load_op: d.depth_load_op.to_pal(),
                        depth_store_op: d.depth_store_op.to_pal(),
                        depth_clear_bits: d.depth_clear_value.to_bits(),
                        stencil_load_op: d.stencil_load_op.to_pal(),
                        stencil_store_op: d.stencil_store_op.to_pal(),
                        stencil_clear: d.stencil_clear_value,
                    })
                }
                None => None,
            };
            pal_cmds.push(PalCommand::BeginRendering(PalRenderPassDesc {
                render_area: render_area.to_pal(),
                color_attachments: pal_colors,
                depth_stencil_attachment: pal_depth,
            }));
            Ok(true)
        }
        RecordedCommand::EndRenderPass => {
            pal_cmds.push(PalCommand::EndRendering);
            Ok(true)
        }
        RecordedCommand::BindRenderPipeline { pipeline } => {
            let p = state.render_pipelines.get(
                pipeline.index,
                pipeline.generation,
                pipeline.device_id,
            )?;
            pal_cmds.push(PalCommand::BindGraphicsPipeline {
                pipeline: p.pipeline_raw,
            });
            Ok(true)
        }
        RecordedCommand::BindRenderGroup {
            pipeline_layout_owner,
            set_index,
            bind_group,
        } => {
            let p = state.render_pipelines.get(
                pipeline_layout_owner.index,
                pipeline_layout_owner.generation,
                pipeline_layout_owner.device_id,
            )?;
            let bg = state.bind_groups.get(
                bind_group.index,
                bind_group.generation,
                bind_group.device_id,
            )?;
            for &vid in &bg.referenced_views {
                extra_views.push(vid);
            }
            pal_cmds.push(PalCommand::BindGraphicsDescriptorSet {
                layout: p.layout_raw,
                set_index: *set_index,
                descriptor_set: bg.set_raw,
            });
            Ok(true)
        }
        RecordedCommand::RenderPushConstants {
            pipeline_layout_owner,
            stages,
            offset,
            data,
        } => {
            let p = state.render_pipelines.get(
                pipeline_layout_owner.index,
                pipeline_layout_owner.generation,
                pipeline_layout_owner.device_id,
            )?;
            let end = (*offset as usize)
                .checked_add(data.len())
                .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfBounds, "Push Constants 溢れ"))?;
            if end > p.push_constant_size as usize {
                return Err(GpuError::new(
                    GpuErrorKind::OutOfBounds,
                    "Push Constants がパイプライン上限超過です",
                ));
            }
            pal_cmds.push(PalCommand::PushConstants {
                layout: p.layout_raw,
                stages: stages.to_pal(),
                offset: *offset,
                data: data.clone(),
            });
            Ok(true)
        }
        RecordedCommand::SetViewport(vp) => {
            pal_cmds.push(PalCommand::SetViewport(vp.to_pal()));
            Ok(true)
        }
        RecordedCommand::SetScissor(sc) => {
            pal_cmds.push(PalCommand::SetScissor(sc.to_pal()));
            Ok(true)
        }
        RecordedCommand::SetBlendConstants(c) => {
            let bits = [
                c.first().copied().unwrap_or(0.0).to_bits(),
                c.get(1).copied().unwrap_or(0.0).to_bits(),
                c.get(2).copied().unwrap_or(0.0).to_bits(),
                c.get(3).copied().unwrap_or(0.0).to_bits(),
            ];
            pal_cmds.push(PalCommand::SetBlendConstants(bits));
            Ok(true)
        }
        RecordedCommand::SetStencilReference(r) => {
            pal_cmds.push(PalCommand::SetStencilReference(*r));
            Ok(true)
        }
        RecordedCommand::BindVertexBuffer {
            slot,
            buffer,
            offset,
        } => {
            let b = state
                .buffers
                .get(buffer.index, buffer.generation, buffer.device_id)?;
            pal_cmds.push(PalCommand::BindVertexBuffer {
                slot: *slot,
                buffer: b.raw,
                offset: *offset,
            });
            Ok(true)
        }
        RecordedCommand::BindIndexBuffer {
            buffer,
            offset,
            format,
        } => {
            let b = state
                .buffers
                .get(buffer.index, buffer.generation, buffer.device_id)?;
            pal_cmds.push(PalCommand::BindIndexBuffer {
                buffer: b.raw,
                offset: *offset,
                index_type: match format {
                    IndexFormat::Uint16 => PalIndexType::Uint16,
                    IndexFormat::Uint32 => PalIndexType::Uint32,
                },
            });
            Ok(true)
        }
        RecordedCommand::Draw {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        } => {
            pal_cmds.push(PalCommand::Draw {
                vertex_count: *vertex_count,
                instance_count: *instance_count,
                first_vertex: *first_vertex,
                first_instance: *first_instance,
            });
            Ok(true)
        }
        RecordedCommand::DrawIndexed {
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        } => {
            pal_cmds.push(PalCommand::DrawIndexed {
                index_count: *index_count,
                instance_count: *instance_count,
                first_index: *first_index,
                vertex_offset: *vertex_offset,
                first_instance: *first_instance,
            });
            Ok(true)
        }
        RecordedCommand::DrawIndirect {
            buffer,
            offset,
            draw_count,
            stride,
        } => {
            let need = if *draw_count == 0 {
                0
            } else {
                ((*draw_count as u64).saturating_sub(1))
                    .saturating_mul(*stride as u64)
                    .saturating_add(16)
            };
            let raw = validate_indirect_buf(state, *buffer, *offset, need)?;
            pal_cmds.push(PalCommand::DrawIndirect {
                buffer: raw,
                offset: *offset,
                draw_count: *draw_count,
                stride: *stride,
            });
            Ok(true)
        }
        RecordedCommand::DrawIndexedIndirect {
            buffer,
            offset,
            draw_count,
            stride,
        } => {
            let need = if *draw_count == 0 {
                0
            } else {
                ((*draw_count as u64).saturating_sub(1))
                    .saturating_mul(*stride as u64)
                    .saturating_add(20)
            };
            let raw = validate_indirect_buf(state, *buffer, *offset, need)?;
            pal_cmds.push(PalCommand::DrawIndexedIndirect {
                buffer: raw,
                offset: *offset,
                draw_count: *draw_count,
                stride: *stride,
            });
            Ok(true)
        }
        RecordedCommand::DrawIndirectCount {
            buffer,
            offset,
            count_buffer,
            count_offset,
            max_draw_count,
            stride,
        } => {
            if !draw_indirect_count_supported {
                return Err(GpuError::new(
                    GpuErrorKind::FeatureNotSupported,
                    "このアダプタは draw_indirect_count 非対応です",
                ));
            }
            let need = if *max_draw_count == 0 {
                0
            } else {
                ((*max_draw_count as u64).saturating_sub(1))
                    .saturating_mul(*stride as u64)
                    .saturating_add(16)
            };
            let raw = validate_indirect_buf(state, *buffer, *offset, need)?;
            let craw = validate_indirect_buf(state, *count_buffer, *count_offset, 4)?;
            pal_cmds.push(PalCommand::DrawIndirectCount {
                buffer: raw,
                offset: *offset,
                count_buffer: craw,
                count_offset: *count_offset,
                max_draw_count: *max_draw_count,
                stride: *stride,
            });
            Ok(true)
        }
        RecordedCommand::DrawIndexedIndirectCount {
            buffer,
            offset,
            count_buffer,
            count_offset,
            max_draw_count,
            stride,
        } => {
            if !draw_indirect_count_supported {
                return Err(GpuError::new(
                    GpuErrorKind::FeatureNotSupported,
                    "このアダプタは draw_indirect_count 非対応です",
                ));
            }
            let need = if *max_draw_count == 0 {
                0
            } else {
                ((*max_draw_count as u64).saturating_sub(1))
                    .saturating_mul(*stride as u64)
                    .saturating_add(20)
            };
            let raw = validate_indirect_buf(state, *buffer, *offset, need)?;
            let craw = validate_indirect_buf(state, *count_buffer, *count_offset, 4)?;
            pal_cmds.push(PalCommand::DrawIndexedIndirectCount {
                buffer: raw,
                offset: *offset,
                count_buffer: craw,
                count_offset: *count_offset,
                max_draw_count: *max_draw_count,
                stride: *stride,
            });
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn build_buf_img_regions(
    tex_desc: crate::texture::TextureDescriptor,
    buf_size: u64,
    regions: &[BufferTextureCopyRegion],
) -> GpuResult<Vec<PalBufferImageCopy>> {
    let mut out = Vec::with_capacity(regions.len());
    for r in regions {
        let (row_len, img_h, _) = validate_buffer_texture_copy(tex_desc, buf_size, r)?;
        let aspect: PalImageAspect = r.aspect.resolve_for_format(tex_desc.format);
        out.push(PalBufferImageCopy {
            buffer_offset: r.buffer_offset,
            buffer_row_length: row_len,
            buffer_image_height: img_h,
            aspect,
            mip_level: r.mip_level,
            base_array_layer: r.base_array_layer,
            layer_count: r.layer_count,
            image_offset: [
                r.texture_offset.0 as i32,
                r.texture_offset.1 as i32,
                r.texture_offset.2 as i32,
            ],
            image_extent: [r.texture_extent.0, r.texture_extent.1, r.texture_extent.2],
        });
    }
    Ok(out)
}

pub(crate) fn mark_image_core_used(
    state: &mut DeviceState,
    tex_id: crate::handle::TextureId,
    ticket: crate::handle::SubmissionTicket,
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
    ticket: crate::handle::SubmissionTicket,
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
        crate::device::DeviceBackend::Mock(mock) => Some(mock.render_stats),
        _ => None,
    }
}
