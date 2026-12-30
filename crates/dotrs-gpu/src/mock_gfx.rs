use alloc::vec;
use alloc::vec::Vec;

use dotrs_gpu_pal::{PalBufferImageCopy, PalCommand, PalImageCopy, PalImageLayout};

use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::SubmissionTicket;
use crate::mock::MockState;
use crate::render_types::TextureFormat;
use crate::texture::TextureDescriptor;
use crate::types::{BufferDescriptor, BufferUsage};

/// `MockBackend` が記録した Graphics / Texture 統計カウンタです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct MockRenderStats {
    pub render_pass_count: u64,
    pub draw_count: u64,
    pub indirect_draw_count: u64,
    pub texture_barrier_count: u64,
}

pub(crate) struct MockSubresource {
    pub(crate) mip: u32,
    pub(crate) layer: u32,
    pub(crate) offset: usize,
    pub(crate) row_bytes: usize,
    pub(crate) rows: usize,
    pub(crate) depth: usize,
}

pub(crate) struct MockImage {
    pub(crate) desc: TextureDescriptor,
    pub(crate) data: Vec<u8>,
    pub(crate) subresources: Vec<MockSubresource>,
}

pub(crate) struct MockView {
    pub(crate) id: u64,
    pub(crate) image_id: u64,
    pub(crate) format: TextureFormat,
    pub(crate) base_mip: u32,
    pub(crate) base_layer: u32,
}

pub(crate) const MOCK_IMAGE_MAX_BYTES: usize = 16 * 1024 * 1024;

impl MockState {
    pub(crate) fn create_image(&mut self, desc: TextureDescriptor) -> GpuResult<u64> {
        let id = self.alloc_id();
        let mut subresources = Vec::new();
        let mut total = 0usize;
        let can_back = !desc.format.is_bc_compressed();
        if can_back {
            let bpb = desc.format.bytes_per_block() as usize;
            for mip in 0..desc.mip_level_count {
                let (mw, mh, md) = desc.mip_extent(mip);
                let row_bytes = (mw as usize).saturating_mul(bpb);
                let rows = mh as usize;
                let depth = md as usize;
                let slice_bytes = row_bytes.saturating_mul(rows).saturating_mul(depth);
                for layer in 0..desc.array_layer_count {
                    let Some(next) = total.checked_add(slice_bytes) else {
                        return Err(GpuError::new(
                            GpuErrorKind::OutOfMemory,
                            "Mock Image サイズが溢れました",
                        ));
                    };
                    subresources.push(MockSubresource {
                        mip,
                        layer,
                        offset: total,
                        row_bytes,
                        rows,
                        depth,
                    });
                    total = next;
                }
            }
        }
        let data = if can_back && total <= MOCK_IMAGE_MAX_BYTES {
            vec![0u8; total]
        } else {
            subresources.clear();
            Vec::new()
        };
        self.images.push((
            id,
            MockImage {
                desc,
                data,
                subresources,
            },
        ));
        Ok(id)
    }

    pub(crate) fn destroy_image(&mut self, id: u64) {
        if let Some(pos) = self.images.iter().position(|(k, _)| *k == id) {
            let _ = self.images.swap_remove(pos);
        }
    }

    pub(crate) fn create_image_view(
        &mut self,
        image_id: u64,
        format: TextureFormat,
        base_mip: u32,
        base_layer: u32,
    ) -> u64 {
        let id = self.alloc_id();
        self.image_views.push(MockView {
            id,
            image_id,
            format,
            base_mip,
            base_layer,
        });
        id
    }

    pub(crate) fn destroy_image_view(&mut self, id: u64) {
        if let Some(pos) = self.image_views.iter().position(|v| v.id == id) {
            let _ = self.image_views.swap_remove(pos);
        }
    }

    pub(crate) fn apply_gfx_command(&mut self, cmd: &PalCommand) -> GpuResult<bool> {
        match cmd {
            PalCommand::ImageBarriers(bars) => {
                self.render_stats.texture_barrier_count = self
                    .render_stats
                    .texture_barrier_count
                    .saturating_add(bars.len() as u64);
                Ok(true)
            }
            PalCommand::CopyBufferToImage {
                src_buffer,
                dst_image,
                regions,
                ..
            } => {
                for r in regions {
                    self.mock_copy_buf_to_img(*src_buffer, *dst_image, r)?;
                }
                Ok(true)
            }
            PalCommand::CopyImageToBuffer {
                src_image,
                dst_buffer,
                regions,
                ..
            } => {
                for r in regions {
                    self.mock_copy_img_to_buf(*src_image, *dst_buffer, r)?;
                }
                Ok(true)
            }
            PalCommand::CopyImageToImage {
                src_image,
                dst_image,
                regions,
                ..
            } => {
                for r in regions {
                    self.mock_copy_img_to_img(*src_image, *dst_image, r)?;
                }
                Ok(true)
            }
            PalCommand::BeginRendering(rp) => {
                self.render_stats.render_pass_count =
                    self.render_stats.render_pass_count.saturating_add(1);
                for c in &rp.color_attachments {
                    if c.load_op == dotrs_gpu_pal::PalLoadOp::Clear {
                        self.mock_clear_view_color(c.image_view, c.clear_raw);
                    }
                }
                if let Some(d) = rp.depth_stencil_attachment
                    && d.depth_load_op == dotrs_gpu_pal::PalLoadOp::Clear
                {
                    self.mock_clear_view_depth(d.image_view, d.depth_clear_bits);
                }
                Ok(true)
            }
            PalCommand::EndRendering
            | PalCommand::BindGraphicsPipeline { .. }
            | PalCommand::BindGraphicsDescriptorSet { .. }
            | PalCommand::SetViewport(_)
            | PalCommand::SetScissor(_)
            | PalCommand::SetBlendConstants(_)
            | PalCommand::SetStencilReference(_)
            | PalCommand::BindVertexBuffer { .. }
            | PalCommand::BindIndexBuffer { .. } => Ok(true),
            PalCommand::Draw { .. } | PalCommand::DrawIndexed { .. } => {
                self.render_stats.draw_count = self.render_stats.draw_count.saturating_add(1);
                Ok(true)
            }
            PalCommand::DrawIndirect { .. }
            | PalCommand::DrawIndexedIndirect { .. }
            | PalCommand::DrawIndirectCount { .. }
            | PalCommand::DrawIndexedIndirectCount { .. } => {
                self.render_stats.indirect_draw_count =
                    self.render_stats.indirect_draw_count.saturating_add(1);
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn mock_clear_view_color(&mut self, view_id: u64, raw: [u32; 4]) {
        let Some(view) = self.image_views.iter().find(|v| v.id == view_id) else {
            return;
        };
        let (img_id, fmt, mip, layer) =
            (view.image_id, view.format, view.base_mip, view.base_layer);
        let Some((_, img)) = self.images.iter_mut().find(|(k, _)| *k == img_id) else {
            return;
        };
        let Some(sub) = img
            .subresources
            .iter()
            .find(|s| s.mip == mip && s.layer == layer)
        else {
            return;
        };
        let texel = encode_clear_texel(fmt, raw);
        let bpp = texel.len();
        if bpp == 0 {
            return;
        }
        let len = sub
            .row_bytes
            .saturating_mul(sub.rows)
            .saturating_mul(sub.depth);
        let end = sub.offset.saturating_add(len);
        if let Some(slice) = img.data.get_mut(sub.offset..end) {
            for px in slice.chunks_exact_mut(bpp) {
                px.copy_from_slice(&texel);
            }
        }
    }

    fn mock_clear_view_depth(&mut self, view_id: u64, depth_bits: u32) {
        let Some(view) = self.image_views.iter().find(|v| v.id == view_id) else {
            return;
        };
        let (img_id, fmt, mip, layer) =
            (view.image_id, view.format, view.base_mip, view.base_layer);
        let Some((_, img)) = self.images.iter_mut().find(|(k, _)| *k == img_id) else {
            return;
        };
        let Some(sub) = img
            .subresources
            .iter()
            .find(|s| s.mip == mip && s.layer == layer)
        else {
            return;
        };
        let len = sub
            .row_bytes
            .saturating_mul(sub.rows)
            .saturating_mul(sub.depth);
        let end = sub.offset.saturating_add(len);
        if let Some(slice) = img.data.get_mut(sub.offset..end) {
            if matches!(fmt, TextureFormat::Depth32Float) {
                let bytes = depth_bits.to_le_bytes();
                for px in slice.chunks_exact_mut(4) {
                    px.copy_from_slice(&bytes);
                }
            }
        }
    }

    fn mock_copy_buf_to_img(
        &mut self,
        src_buf: u64,
        dst_img: u64,
        r: &PalBufferImageCopy,
    ) -> GpuResult<()> {
        let Some(buf_pos) = self.buffers.iter().position(|(k, _)| *k == src_buf) else {
            return Err(GpuError::new(
                GpuErrorKind::InvalidHandle,
                "Mock 転送元バッファが見つかりません",
            ));
        };
        let Some(img_pos) = self.images.iter().position(|(k, _)| *k == dst_img) else {
            return Err(GpuError::new(
                GpuErrorKind::InvalidHandle,
                "Mock 転送先画像が見つかりません",
            ));
        };
        let buf_data = match self.buffers.get(buf_pos) {
            Some((_, b)) => b.data.lock().clone(),
            None => return Ok(()),
        };
        let Some((_, img)) = self.images.get_mut(img_pos) else {
            return Ok(());
        };
        if img.data.is_empty() {
            return Ok(());
        }
        let bpp = img.desc.format.bytes_per_block() as usize;
        let ox = r.image_offset.first().copied().unwrap_or(0).max(0) as usize;
        let oy = r.image_offset.get(1).copied().unwrap_or(0).max(0) as usize;
        let oz = r.image_offset.get(2).copied().unwrap_or(0).max(0) as usize;
        let ew = r.image_extent.first().copied().unwrap_or(1) as usize;
        let eh = r.image_extent.get(1).copied().unwrap_or(1) as usize;
        let ed = r.image_extent.get(2).copied().unwrap_or(1) as usize;
        let row_bytes = ew.saturating_mul(bpp);
        let src_row_stride = if r.buffer_row_length == 0 {
            row_bytes
        } else {
            (r.buffer_row_length as usize).saturating_mul(bpp)
        };
        let src_slice_rows = if r.buffer_image_height == 0 {
            eh
        } else {
            r.buffer_image_height as usize
        };
        let base_off = r.buffer_offset as usize;
        for li in 0..(r.layer_count as usize) {
            let layer = r.base_array_layer.saturating_add(li as u32);
            let Some(sub) = img
                .subresources
                .iter()
                .find(|s| s.mip == r.mip_level && s.layer == layer)
            else {
                continue;
            };
            for zi in 0..ed {
                let slice_idx = li.saturating_mul(ed).saturating_add(zi);
                let src_z = base_off.saturating_add(
                    slice_idx
                        .saturating_mul(src_slice_rows)
                        .saturating_mul(src_row_stride),
                );
                let dst_z = sub.offset.saturating_add(
                    oz.saturating_add(zi)
                        .saturating_mul(sub.rows)
                        .saturating_mul(sub.row_bytes),
                );
                for yi in 0..eh {
                    let s0 = src_z.saturating_add(yi.saturating_mul(src_row_stride));
                    let d0 = dst_z
                        .saturating_add(oy.saturating_add(yi).saturating_mul(sub.row_bytes))
                        .saturating_add(ox.saturating_mul(bpp));
                    if let (Some(src), Some(dst)) = (
                        buf_data.get(s0..s0.saturating_add(row_bytes)),
                        img.data.get_mut(d0..d0.saturating_add(row_bytes)),
                    ) {
                        dst.copy_from_slice(src);
                    }
                }
            }
        }
        Ok(())
    }

    fn mock_copy_img_to_buf(
        &mut self,
        src_img: u64,
        dst_buf: u64,
        r: &PalBufferImageCopy,
    ) -> GpuResult<()> {
        let Some(img_pos) = self.images.iter().position(|(k, _)| *k == src_img) else {
            return Err(GpuError::new(
                GpuErrorKind::InvalidHandle,
                "Mock 転送元画像が見つかりません",
            ));
        };
        let Some(buf_pos) = self.buffers.iter().position(|(k, _)| *k == dst_buf) else {
            return Err(GpuError::new(
                GpuErrorKind::InvalidHandle,
                "Mock 転送先バッファが見つかりません",
            ));
        };
        let (img_desc, img_data, subs) = match self.images.get(img_pos) {
            Some((_, i)) => {
                if i.data.is_empty() {
                    return Ok(());
                }
                let s: Vec<(u32, u32, usize, usize, usize)> = i
                    .subresources
                    .iter()
                    .map(|x| (x.mip, x.layer, x.offset, x.row_bytes, x.rows))
                    .collect();
                (i.desc, i.data.clone(), s)
            }
            None => return Ok(()),
        };
        let Some((_, buf)) = self.buffers.get_mut(buf_pos) else {
            return Ok(());
        };
        let bpp = img_desc.format.bytes_per_block() as usize;
        let ox = r.image_offset.first().copied().unwrap_or(0).max(0) as usize;
        let oy = r.image_offset.get(1).copied().unwrap_or(0).max(0) as usize;
        let oz = r.image_offset.get(2).copied().unwrap_or(0).max(0) as usize;
        let ew = r.image_extent.first().copied().unwrap_or(1) as usize;
        let eh = r.image_extent.get(1).copied().unwrap_or(1) as usize;
        let ed = r.image_extent.get(2).copied().unwrap_or(1) as usize;
        let row_bytes = ew.saturating_mul(bpp);
        let dst_row_stride = if r.buffer_row_length == 0 {
            row_bytes
        } else {
            (r.buffer_row_length as usize).saturating_mul(bpp)
        };
        let dst_slice_rows = if r.buffer_image_height == 0 {
            eh
        } else {
            r.buffer_image_height as usize
        };
        let base_off = r.buffer_offset as usize;
        for li in 0..(r.layer_count as usize) {
            let layer = r.base_array_layer.saturating_add(li as u32);
            let Some(&(_, _, s_off, s_rb, s_rows)) = subs
                .iter()
                .find(|&&(m, l, _, _, _)| m == r.mip_level && l == layer)
            else {
                continue;
            };
            for zi in 0..ed {
                let slice_idx = li.saturating_mul(ed).saturating_add(zi);
                let dst_z = base_off.saturating_add(
                    slice_idx
                        .saturating_mul(dst_slice_rows)
                        .saturating_mul(dst_row_stride),
                );
                let src_z = s_off.saturating_add(
                    oz.saturating_add(zi)
                        .saturating_mul(s_rows)
                        .saturating_mul(s_rb),
                );
                for yi in 0..eh {
                    let s0 = src_z
                        .saturating_add(oy.saturating_add(yi).saturating_mul(s_rb))
                        .saturating_add(ox.saturating_mul(bpp));
                    let d0 = dst_z.saturating_add(yi.saturating_mul(dst_row_stride));
                    let mut buf_locked = buf.data.lock();
                    if let (Some(src), Some(dst)) = (
                        img_data.get(s0..s0.saturating_add(row_bytes)),
                        buf_locked.get_mut(d0..d0.saturating_add(row_bytes)),
                    ) {
                        dst.copy_from_slice(src);
                    }
                }
            }
        }
        Ok(())
    }

    fn mock_copy_img_to_img(
        &mut self,
        src_img: u64,
        dst_img: u64,
        r: &PalImageCopy,
    ) -> GpuResult<()> {
        let Some(src_pos) = self.images.iter().position(|(k, _)| *k == src_img) else {
            return Ok(());
        };
        let Some(src_data) = self.images.get(src_pos).map(|(_, i)| i.data.clone()) else {
            return Ok(());
        };
        let Some((src_desc, src_sub)) = self.images.get(src_pos).and_then(|(_, i)| {
            let s = i
                .subresources
                .iter()
                .find(|s| s.mip == r.src_mip_level && s.layer == r.src_base_array_layer)?;
            Some((i.desc, (s.offset, s.row_bytes, s.rows)))
        }) else {
            return Ok(());
        };
        let Some(dst_pos) = self.images.iter().position(|(k, _)| *k == dst_img) else {
            return Ok(());
        };
        let Some((_, dst)) = self.images.get_mut(dst_pos) else {
            return Ok(());
        };
        let Some(dst_sub) = dst
            .subresources
            .iter()
            .find(|s| s.mip == r.dst_mip_level && s.layer == r.dst_base_array_layer)
        else {
            return Ok(());
        };
        let bpp = src_desc.format.bytes_per_block() as usize;
        let ew = r.extent.first().copied().unwrap_or(1) as usize;
        let eh = r.extent.get(1).copied().unwrap_or(1) as usize;
        let row_bytes = ew.saturating_mul(bpp);
        let sox = r.src_offset.first().copied().unwrap_or(0).max(0) as usize;
        let soy = r.src_offset.get(1).copied().unwrap_or(0).max(0) as usize;
        let dox = r.dst_offset.first().copied().unwrap_or(0).max(0) as usize;
        let doy = r.dst_offset.get(1).copied().unwrap_or(0).max(0) as usize;
        for yi in 0..eh {
            let s0 = src_sub
                .0
                .saturating_add(soy.saturating_add(yi).saturating_mul(src_sub.1))
                .saturating_add(sox.saturating_mul(bpp));
            let d0 = dst_sub
                .offset
                .saturating_add(doy.saturating_add(yi).saturating_mul(dst_sub.row_bytes))
                .saturating_add(dox.saturating_mul(bpp));
            if let (Some(src), Some(dst_slice)) = (
                src_data.get(s0..s0.saturating_add(row_bytes)),
                dst.data.get_mut(d0..d0.saturating_add(row_bytes)),
            ) {
                dst_slice.copy_from_slice(src);
            }
        }
        Ok(())
    }

    pub(crate) fn _dummy_ref(
        &self,
    ) -> (
        PalImageLayout,
        SubmissionTicket,
        BufferDescriptor,
        BufferUsage,
    ) {
        (
            PalImageLayout::Undefined,
            SubmissionTicket(self.last_ticket),
            BufferDescriptor::new(
                4,
                BufferUsage::COPY_SRC,
                crate::types::MemoryLocation::CpuToGpu,
            ),
            BufferUsage::COPY_SRC,
        )
    }
}

fn f32_to_unorm8(v: f32) -> u8 {
    let clamped = if v <= 0.0 {
        0.0
    } else if v >= 1.0 {
        1.0
    } else {
        v
    };
    ((clamped * 255.0) + 0.5) as u8
}

fn encode_clear_texel(fmt: TextureFormat, raw: [u32; 4]) -> Vec<u8> {
    let r = f32::from_bits(raw.first().copied().unwrap_or(0));
    let g = f32::from_bits(raw.get(1).copied().unwrap_or(0));
    let b = f32::from_bits(raw.get(2).copied().unwrap_or(0));
    let a = f32::from_bits(raw.get(3).copied().unwrap_or(0));
    match fmt {
        TextureFormat::R8Unorm => alloc::vec![f32_to_unorm8(r)],
        TextureFormat::Rg8Unorm => alloc::vec![f32_to_unorm8(r), f32_to_unorm8(g)],
        TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb => alloc::vec![
            f32_to_unorm8(r),
            f32_to_unorm8(g),
            f32_to_unorm8(b),
            f32_to_unorm8(a),
        ],
        TextureFormat::Bgra8Unorm | TextureFormat::Bgra8UnormSrgb => alloc::vec![
            f32_to_unorm8(b),
            f32_to_unorm8(g),
            f32_to_unorm8(r),
            f32_to_unorm8(a),
        ],
        TextureFormat::R32Uint | TextureFormat::R32Sint | TextureFormat::R32Float => {
            raw.first().copied().unwrap_or(0).to_le_bytes().to_vec()
        }
        TextureFormat::Rgba16Float => {
            let mut out = Vec::with_capacity(8);
            for &bits in &raw {
                out.extend_from_slice(&f32_bits_to_f16_bits(bits).to_le_bytes());
            }
            out
        }
        _ => vec![0u8; fmt.bytes_per_block() as usize],
    }
}

fn f32_bits_to_f16_bits(bits: u32) -> u16 {
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 1 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        return sign;
    }
    sign | ((e as u16) << 10) | ((mant >> 13) as u16)
}
