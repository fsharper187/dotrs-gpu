use alloc::vec::Vec;

use crate::types::PalCommand;
use crate::types_gfx::{PalBufferImageCopy, PalIndexType, PalLoadOp, PalStoreOp};
use crate::vk_defs::*;
use crate::vk_fns::DeviceCore13Fns;
use crate::vk_graphics::{format_has_stencil, layout_to_vk};
use crate::vk_types_graphics::*;

fn load_op_to_vk(op: PalLoadOp) -> i32 {
    match op {
        PalLoadOp::Load => 0,
        PalLoadOp::Clear => 1,
        PalLoadOp::DontCare => 2,
    }
}

fn store_op_to_vk(op: PalStoreOp) -> i32 {
    match op {
        PalStoreOp::Store => 0,
        PalStoreOp::DontCare => 1,
    }
}

pub(crate) fn record_graphics_command(
    fns: &DeviceCore13Fns,
    cmd_buf: VkCommandBuffer,
    cmd: &PalCommand,
    multi_draw_indirect: bool,
) -> bool {
    match cmd {
        PalCommand::ImageBarriers(barriers) => {
            let vk_bars: Vec<VkImageMemoryBarrier2> = barriers
                .iter()
                .map(|b| VkImageMemoryBarrier2 {
                    sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    pNext: core::ptr::null(),
                    srcStageMask: b.src_stage,
                    srcAccessMask: b.src_access,
                    dstStageMask: b.dst_stage,
                    dstAccessMask: b.dst_access,
                    oldLayout: layout_to_vk(b.old_layout),
                    newLayout: layout_to_vk(b.new_layout),
                    srcQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
                    dstQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
                    image: b.image,
                    subresourceRange: VkImageSubresourceRange {
                        aspectMask: b.aspect.0,
                        baseMipLevel: b.base_mip_level,
                        levelCount: b.mip_level_count,
                        baseArrayLayer: b.base_array_layer,
                        layerCount: b.array_layer_count,
                    },
                })
                .collect();
            if !vk_bars.is_empty() {
                let dep = VkDependencyInfo {
                    sType: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                    pNext: core::ptr::null(),
                    dependencyFlags: 0,
                    memoryBarrierCount: 0,
                    pMemoryBarriers: core::ptr::null(),
                    bufferMemoryBarrierCount: 0,
                    pBufferMemoryBarriers: core::ptr::null(),
                    imageMemoryBarrierCount: vk_bars.len() as u32,
                    pImageMemoryBarriers: vk_bars.as_ptr().cast(),
                };
                unsafe { (fns.cmd_pipeline_barrier2)(cmd_buf, &dep) };
            }
            true
        }
        PalCommand::CopyBufferToImage {
            src_buffer,
            dst_image,
            dst_layout,
            regions,
        } => {
            let vk_regs: Vec<VkBufferImageCopy2> = regions.iter().map(conv_buf_img_copy).collect();
            let info = VkCopyBufferToImageInfo2 {
                sType: VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
                pNext: core::ptr::null(),
                srcBuffer: *src_buffer,
                dstImage: *dst_image,
                dstImageLayout: layout_to_vk(*dst_layout),
                regionCount: vk_regs.len() as u32,
                pRegions: vk_regs.as_ptr(),
            };
            unsafe { (fns.gfx.cmd_copy_buffer_to_image2)(cmd_buf, &info) };
            true
        }
        PalCommand::CopyImageToBuffer {
            src_image,
            src_layout,
            dst_buffer,
            regions,
        } => {
            let vk_regs: Vec<VkBufferImageCopy2> = regions.iter().map(conv_buf_img_copy).collect();
            let info = VkCopyImageToBufferInfo2 {
                sType: VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
                pNext: core::ptr::null(),
                srcImage: *src_image,
                srcImageLayout: layout_to_vk(*src_layout),
                dstBuffer: *dst_buffer,
                regionCount: vk_regs.len() as u32,
                pRegions: vk_regs.as_ptr(),
            };
            unsafe { (fns.gfx.cmd_copy_image_to_buffer2)(cmd_buf, &info) };
            true
        }
        PalCommand::CopyImageToImage {
            src_image,
            src_layout,
            dst_image,
            dst_layout,
            regions,
        } => {
            let vk_regs: Vec<VkImageCopy2> = regions
                .iter()
                .map(|r| VkImageCopy2 {
                    sType: VK_STRUCTURE_TYPE_IMAGE_COPY_2,
                    pNext: core::ptr::null(),
                    srcSubresource: VkImageSubresourceLayers {
                        aspectMask: r.src_aspect.0,
                        mipLevel: r.src_mip_level,
                        baseArrayLayer: r.src_base_array_layer,
                        layerCount: r.src_layer_count,
                    },
                    srcOffset: VkOffset3D {
                        x: r.src_offset.first().copied().unwrap_or(0),
                        y: r.src_offset.get(1).copied().unwrap_or(0),
                        z: r.src_offset.get(2).copied().unwrap_or(0),
                    },
                    dstSubresource: VkImageSubresourceLayers {
                        aspectMask: r.dst_aspect.0,
                        mipLevel: r.dst_mip_level,
                        baseArrayLayer: r.dst_base_array_layer,
                        layerCount: r.dst_layer_count,
                    },
                    dstOffset: VkOffset3D {
                        x: r.dst_offset.first().copied().unwrap_or(0),
                        y: r.dst_offset.get(1).copied().unwrap_or(0),
                        z: r.dst_offset.get(2).copied().unwrap_or(0),
                    },
                    extent: VkExtent3D {
                        width: r.extent.first().copied().unwrap_or(1),
                        height: r.extent.get(1).copied().unwrap_or(1),
                        depth: r.extent.get(2).copied().unwrap_or(1),
                    },
                })
                .collect();
            let info = VkCopyImageInfo2 {
                sType: VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
                pNext: core::ptr::null(),
                srcImage: *src_image,
                srcImageLayout: layout_to_vk(*src_layout),
                dstImage: *dst_image,
                dstImageLayout: layout_to_vk(*dst_layout),
                regionCount: vk_regs.len() as u32,
                pRegions: vk_regs.as_ptr(),
            };
            unsafe { (fns.gfx.cmd_copy_image2)(cmd_buf, &info) };
            true
        }
        PalCommand::BeginRendering(rp) => {
            let colors: Vec<VkRenderingAttachmentInfo> = rp
                .color_attachments
                .iter()
                .map(|c| VkRenderingAttachmentInfo {
                    sType: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                    pNext: core::ptr::null(),
                    imageView: c.image_view,
                    imageLayout: layout_to_vk(c.layout),
                    resolveMode: 0,
                    resolveImageView: 0,
                    resolveImageLayout: 0,
                    loadOp: load_op_to_vk(c.load_op),
                    storeOp: store_op_to_vk(c.store_op),
                    clearValue: VkClearValue { raw: c.clear_raw },
                })
                .collect();
            let depth_att = rp
                .depth_stencil_attachment
                .map(|d| VkRenderingAttachmentInfo {
                    sType: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                    pNext: core::ptr::null(),
                    imageView: d.image_view,
                    imageLayout: layout_to_vk(d.layout),
                    resolveMode: 0,
                    resolveImageView: 0,
                    resolveImageLayout: 0,
                    loadOp: load_op_to_vk(d.depth_load_op),
                    storeOp: store_op_to_vk(d.depth_store_op),
                    clearValue: VkClearValue {
                        raw: [d.depth_clear_bits, d.stencil_clear, 0, 0],
                    },
                });
            let stencil_att = rp.depth_stencil_attachment.and_then(|d| {
                if format_has_stencil(d.format) {
                    Some(VkRenderingAttachmentInfo {
                        sType: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                        pNext: core::ptr::null(),
                        imageView: d.image_view,
                        imageLayout: layout_to_vk(d.layout),
                        resolveMode: 0,
                        resolveImageView: 0,
                        resolveImageLayout: 0,
                        loadOp: load_op_to_vk(d.stencil_load_op),
                        storeOp: store_op_to_vk(d.stencil_store_op),
                        clearValue: VkClearValue {
                            raw: [d.depth_clear_bits, d.stencil_clear, 0, 0],
                        },
                    })
                } else {
                    None
                }
            });
            let info = VkRenderingInfo {
                sType: VK_STRUCTURE_TYPE_RENDERING_INFO,
                pNext: core::ptr::null(),
                flags: 0,
                renderArea: VkRect2D {
                    offset: VkOffset2D {
                        x: rp.render_area.x,
                        y: rp.render_area.y,
                    },
                    extent: VkExtent2D {
                        width: rp.render_area.width,
                        height: rp.render_area.height,
                    },
                },
                layerCount: 1,
                viewMask: 0,
                colorAttachmentCount: colors.len() as u32,
                pColorAttachments: if colors.is_empty() {
                    core::ptr::null()
                } else {
                    colors.as_ptr()
                },
                pDepthAttachment: depth_att.as_ref().map_or(core::ptr::null(), |d| d),
                pStencilAttachment: stencil_att.as_ref().map_or(core::ptr::null(), |s| s),
            };
            unsafe {
                (fns.gfx.cmd_begin_rendering)(cmd_buf, &info);
                let vp = VkViewport {
                    x: rp.render_area.x as f32,
                    y: rp.render_area.y as f32,
                    width: rp.render_area.width as f32,
                    height: rp.render_area.height as f32,
                    minDepth: 0.0,
                    maxDepth: 1.0,
                };
                (fns.gfx.cmd_set_viewport)(cmd_buf, 0, 1, &vp);
                (fns.gfx.cmd_set_scissor)(cmd_buf, 0, 1, &info.renderArea);
                let zero_blend = [0u32; 4];
                (fns.gfx.cmd_set_blend_constants)(cmd_buf, &zero_blend);
                (fns.gfx.cmd_set_stencil_reference)(cmd_buf, VK_STENCIL_FACE_FRONT_AND_BACK, 0);
            }
            true
        }
        PalCommand::EndRendering => {
            unsafe { (fns.gfx.cmd_end_rendering)(cmd_buf) };
            true
        }
        PalCommand::BindGraphicsPipeline { pipeline } => {
            unsafe { (fns.cmd_bind_pipeline)(cmd_buf, VK_PIPELINE_BIND_POINT_GRAPHICS, *pipeline) };
            true
        }
        PalCommand::BindGraphicsDescriptorSet {
            layout,
            set_index,
            descriptor_set,
        } => {
            unsafe {
                (fns.cmd_bind_descriptor_sets)(
                    cmd_buf,
                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                    *layout,
                    *set_index,
                    1,
                    descriptor_set,
                    0,
                    core::ptr::null(),
                );
            }
            true
        }
        PalCommand::SetViewport(vp) => {
            let v = VkViewport {
                x: f32::from_bits(vp.x_bits),
                y: f32::from_bits(vp.y_bits),
                width: f32::from_bits(vp.width_bits),
                height: f32::from_bits(vp.height_bits),
                minDepth: f32::from_bits(vp.min_depth_bits),
                maxDepth: f32::from_bits(vp.max_depth_bits),
            };
            unsafe { (fns.gfx.cmd_set_viewport)(cmd_buf, 0, 1, &v) };
            true
        }
        PalCommand::SetScissor(sc) => {
            let r = VkRect2D {
                offset: VkOffset2D { x: sc.x, y: sc.y },
                extent: VkExtent2D {
                    width: sc.width,
                    height: sc.height,
                },
            };
            unsafe { (fns.gfx.cmd_set_scissor)(cmd_buf, 0, 1, &r) };
            true
        }
        PalCommand::SetBlendConstants(bits) => {
            unsafe { (fns.gfx.cmd_set_blend_constants)(cmd_buf, bits) };
            true
        }
        PalCommand::SetStencilReference(reference) => {
            unsafe {
                (fns.gfx.cmd_set_stencil_reference)(
                    cmd_buf,
                    VK_STENCIL_FACE_FRONT_AND_BACK,
                    *reference,
                );
            }
            true
        }
        PalCommand::BindVertexBuffer {
            slot,
            buffer,
            offset,
        } => {
            unsafe { (fns.gfx.cmd_bind_vertex_buffers)(cmd_buf, *slot, 1, buffer, offset) };
            true
        }
        PalCommand::BindIndexBuffer {
            buffer,
            offset,
            index_type,
        } => {
            let it = match index_type {
                PalIndexType::Uint16 => 0,
                PalIndexType::Uint32 => 1,
            };
            unsafe { (fns.gfx.cmd_bind_index_buffer)(cmd_buf, *buffer, *offset, it) };
            true
        }
        PalCommand::Draw {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        } => {
            unsafe {
                (fns.gfx.cmd_draw)(
                    cmd_buf,
                    *vertex_count,
                    *instance_count,
                    *first_vertex,
                    *first_instance,
                );
            }
            true
        }
        PalCommand::DrawIndexed {
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        } => {
            unsafe {
                (fns.gfx.cmd_draw_indexed)(
                    cmd_buf,
                    *index_count,
                    *instance_count,
                    *first_index,
                    *vertex_offset,
                    *first_instance,
                );
            }
            true
        }
        PalCommand::DrawIndirect {
            buffer,
            offset,
            draw_count,
            stride,
        } => {
            if *draw_count > 1 && !multi_draw_indirect {
                for i in 0..*draw_count {
                    let off = offset.saturating_add((i as u64).saturating_mul(*stride as u64));
                    unsafe { (fns.gfx.cmd_draw_indirect)(cmd_buf, *buffer, off, 1, *stride) };
                }
            } else {
                unsafe {
                    (fns.gfx.cmd_draw_indirect)(cmd_buf, *buffer, *offset, *draw_count, *stride);
                }
            }
            true
        }
        PalCommand::DrawIndexedIndirect {
            buffer,
            offset,
            draw_count,
            stride,
        } => {
            if *draw_count > 1 && !multi_draw_indirect {
                for i in 0..*draw_count {
                    let off = offset.saturating_add((i as u64).saturating_mul(*stride as u64));
                    unsafe {
                        (fns.gfx.cmd_draw_indexed_indirect)(cmd_buf, *buffer, off, 1, *stride);
                    }
                }
            } else {
                unsafe {
                    (fns.gfx.cmd_draw_indexed_indirect)(
                        cmd_buf,
                        *buffer,
                        *offset,
                        *draw_count,
                        *stride,
                    );
                }
            }
            true
        }
        PalCommand::DrawIndirectCount {
            buffer,
            offset,
            count_buffer,
            count_offset,
            max_draw_count,
            stride,
        } => {
            if let Some(f) = fns.gfx.cmd_draw_indirect_count {
                unsafe {
                    f(
                        cmd_buf,
                        *buffer,
                        *offset,
                        *count_buffer,
                        *count_offset,
                        *max_draw_count,
                        *stride,
                    );
                }
            }
            true
        }
        PalCommand::DrawIndexedIndirectCount {
            buffer,
            offset,
            count_buffer,
            count_offset,
            max_draw_count,
            stride,
        } => {
            if let Some(f) = fns.gfx.cmd_draw_indexed_indirect_count {
                unsafe {
                    f(
                        cmd_buf,
                        *buffer,
                        *offset,
                        *count_buffer,
                        *count_offset,
                        *max_draw_count,
                        *stride,
                    );
                }
            }
            true
        }
        _ => false,
    }
}

fn conv_buf_img_copy(r: &PalBufferImageCopy) -> VkBufferImageCopy2 {
    VkBufferImageCopy2 {
        sType: VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
        pNext: core::ptr::null(),
        bufferOffset: r.buffer_offset,
        bufferRowLength: r.buffer_row_length,
        bufferImageHeight: r.buffer_image_height,
        imageSubresource: VkImageSubresourceLayers {
            aspectMask: r.aspect.0,
            mipLevel: r.mip_level,
            baseArrayLayer: r.base_array_layer,
            layerCount: r.layer_count,
        },
        imageOffset: VkOffset3D {
            x: r.image_offset.first().copied().unwrap_or(0),
            y: r.image_offset.get(1).copied().unwrap_or(0),
            z: r.image_offset.get(2).copied().unwrap_or(0),
        },
        imageExtent: VkExtent3D {
            width: r.image_extent.first().copied().unwrap_or(1),
            height: r.image_extent.get(1).copied().unwrap_or(1),
            depth: r.image_extent.get(2).copied().unwrap_or(1),
        },
    }
}
