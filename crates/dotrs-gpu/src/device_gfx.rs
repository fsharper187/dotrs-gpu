use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use dotrs_gpu_pal::{
    PalColorTargetState, PalGraphicsPipelineDesc, PalImageViewDesc, PalVertexBufferLayout,
};

use crate::allocator::AllocationDomain;
use crate::device::{
    Device, DeviceBackend, DeviceState, ImageCore, RenderPipelineRes, SamplerRes, TextureRes,
    TextureViewRes,
};
use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::{RenderPipelineId, SamplerId, SubmissionTicket, TextureId, TextureViewId};
use crate::pipeline_graphics::RenderPipelineDescriptor;
use crate::texture::{
    SamplerDescriptor, TextureDescriptor, TextureDimension, TextureLayout, TextureUsage,
    TextureViewDescriptor,
};
use crate::types::MemoryLocation;

impl Device {
    /// テクスチャを作成し世代付き `TextureId` を返します（`Optimal` ドメイン・BDA 非付与）。
    pub fn try_create_texture(&self, desc: &TextureDescriptor) -> GpuResult<TextureId> {
        if desc.width == 0 || desc.height == 0 || desc.depth == 0 {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "テクスチャ寸法はすべて 1 以上である必要があります",
            ));
        }
        if desc.mip_level_count == 0 || desc.array_layer_count == 0 {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "mip_level_count / array_layer_count は 1 以上である必要があります",
            ));
        }
        if desc.dimension == TextureDimension::Cube
            && (desc.width != desc.height
                || desc.array_layer_count < 6
                || desc.array_layer_count % 6 != 0)
        {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "Cube テクスチャは正方形かつ array_layer_count が 6 の倍数である必要があります",
            ));
        }
        if desc.format.is_bc_compressed() && !self.capabilities.texture_compression_bc {
            return Err(GpuError::new(
                GpuErrorKind::FeatureNotSupported,
                "このアダプタは BC 圧縮テクスチャ非対応です",
            ));
        }
        if desc.usage.contains(TextureUsage::RENDER_ATTACHMENT) && desc.format.is_bc_compressed() {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "BC 圧縮テクスチャは RENDER_ATTACHMENT にできません",
            ));
        }

        let mut state = self.state.lock();
        if let DeviceBackend::Vulkan(pal) = &state.backend {
            let ff = pal.format_features(desc.format.to_pal());
            if desc.usage.contains(TextureUsage::TEXTURE_BINDING) && !ff.sampled_image {
                return Err(GpuError::new(
                    GpuErrorKind::FeatureNotSupported,
                    "指定フォーマットは SampledImage 非対応です",
                ));
            }
            if desc.usage.contains(TextureUsage::STORAGE_BINDING) && !ff.storage_image {
                return Err(GpuError::new(
                    GpuErrorKind::FeatureNotSupported,
                    "指定フォーマットは StorageImage 非対応です",
                ));
            }
            if desc.usage.contains(TextureUsage::RENDER_ATTACHMENT) {
                if desc.format.is_depth_or_stencil() && !ff.depth_stencil_attachment {
                    return Err(GpuError::new(
                        GpuErrorKind::FeatureNotSupported,
                        "指定フォーマットは Depth/Stencil Attachment 非対応です",
                    ));
                }
                if !desc.format.is_depth_or_stencil() && !ff.color_attachment {
                    return Err(GpuError::new(
                        GpuErrorKind::FeatureNotSupported,
                        "指定フォーマットは Color Attachment 非対応です",
                    ));
                }
            }
        }

        let DeviceState {
            backend,
            allocator,
            textures,
            image_cores,
            next_image_uid,
            ..
        } = &mut *state;

        let (raw_image, alloc) = match backend {
            DeviceBackend::Vulkan(pal) => {
                let (raw, req_size, req_align, type_bits) = pal.create_image(&desc.to_pal())?;
                let sub = match Self::alloc_vulkan_backing(
                    pal,
                    allocator,
                    req_size,
                    req_align,
                    type_bits,
                    MemoryLocation::GpuOnly,
                    AllocationDomain::Optimal,
                    false,
                    desc.dedicated,
                    1,
                ) {
                    Ok(s) => s,
                    Err(e) => {
                        pal.destroy_image(raw);
                        return Err(e);
                    }
                };
                if let Err(e) = pal.bind_image_memory(raw, sub.memory, sub.offset) {
                    pal.destroy_image(raw);
                    if let Ok(Some(m)) = allocator.free(sub) {
                        pal.free_memory(m);
                    }
                    return Err(GpuError::from(e));
                }
                (raw, Some(sub))
            }
            DeviceBackend::BareMetal(drv) => (drv.create_image(&desc.to_pal())?, None),
            DeviceBackend::Mock(mock) => (mock.create_image(*desc)?, None),
        };

        let uid = *next_image_uid;
        *next_image_uid = next_image_uid.saturating_add(1);
        let sub_count = (desc.mip_level_count as usize)
            .checked_mul(desc.array_layer_count as usize)
            .ok_or_else(|| {
                GpuError::new(GpuErrorKind::OutOfMemory, "サブリソース数が溢れました")
            })?;

        image_cores.push(ImageCore {
            uid,
            raw_image,
            alloc,
            active_views: 0,
            texture_retired: false,
            last_ticket: SubmissionTicket(0),
            swapchain_owned: false,
        });
        let (index, generation) = textures.insert(TextureRes {
            uid,
            desc: *desc,
            subresource_layouts: vec![TextureLayout::Undefined; sub_count],
            swapchain_owned: false,
        })?;
        Ok(TextureId::from_parts(index, generation, self.device_id))
    }

    /// テクスチャと既定ビューを同時生成します。
    pub fn try_create_texture_with_view(
        &self,
        desc: &TextureDescriptor,
    ) -> GpuResult<(TextureId, TextureViewId)> {
        let tex = self.try_create_texture(desc)?;
        match self.try_create_texture_view(&TextureViewDescriptor::new(tex)) {
            Ok(view) => Ok((tex, view)),
            Err(e) => {
                let _ = self.try_destroy_texture(tex);
                Err(e)
            }
        }
    }

    /// テクスチャを破棄要求します（即世代進行・全子 View と GPU 完了後に物理回収）。
    pub fn try_destroy_texture(&self, id: TextureId) -> GpuResult<()> {
        let mut state = self.state.lock();
        let tex = state.textures.get(id.index, id.generation, id.device_id)?;
        if tex.swapchain_owned {
            return Err(GpuError::new(
                GpuErrorKind::SwapchainOwnedResource,
                "Swapchain 所有の Texture は直接破棄できません",
            ));
        }
        let uid = tex.uid;
        state
            .textures
            .retire(id.index, id.generation, id.device_id)?;
        if let Some(core) = state.image_cores.iter_mut().find(|c| c.uid == uid) {
            core.texture_retired = true;
        }
        Ok(())
    }

    /// テクスチャビューを作成します。
    pub fn try_create_texture_view(
        &self,
        desc: &TextureViewDescriptor,
    ) -> GpuResult<TextureViewId> {
        let mut state = self.state.lock();
        let tex = state.textures.get(
            desc.texture.index,
            desc.texture.generation,
            desc.texture.device_id,
        )?;
        let parent_uid = tex.uid;
        let tex_desc = tex.desc;
        let resolved_format = desc.format.unwrap_or(tex_desc.format);
        let dim = desc
            .dimension
            .unwrap_or_else(|| tex_desc.default_view_dimension());
        let mip_count = desc
            .mip_level_count
            .unwrap_or_else(|| tex_desc.mip_level_count.saturating_sub(desc.base_mip_level));
        let layer_count = desc.array_layer_count.unwrap_or_else(|| {
            tex_desc
                .array_layer_count
                .saturating_sub(desc.base_array_layer)
        });
        let mip_end = desc
            .base_mip_level
            .checked_add(mip_count)
            .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfBounds, "Mip 範囲が溢れました"))?;
        let layer_end = desc
            .base_array_layer
            .checked_add(layer_count)
            .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfBounds, "Layer 範囲が溢れました"))?;
        if mip_count == 0 || mip_end > tex_desc.mip_level_count {
            return Err(GpuError::new(
                GpuErrorKind::OutOfBounds,
                "TextureView の Mip 範囲が不正です",
            ));
        }
        if layer_count == 0 || layer_end > tex_desc.array_layer_count {
            return Err(GpuError::new(
                GpuErrorKind::OutOfBounds,
                "TextureView の配列レイヤ範囲が不正です",
            ));
        }
        let aspect = desc.aspect.resolve_for_format(resolved_format);
        let raw_image = state
            .image_cores
            .iter()
            .find(|c| c.uid == parent_uid)
            .map(|c| c.raw_image)
            .ok_or_else(|| GpuError::new(GpuErrorKind::InvalidHandle, "親 ImageCore 不在です"))?;

        let raw_view = match &mut state.backend {
            DeviceBackend::Vulkan(pal) => pal.create_image_view(&PalImageViewDesc {
                image: raw_image,
                format: resolved_format.to_pal(),
                dimension: dim.to_pal(),
                aspect,
                base_mip_level: desc.base_mip_level,
                mip_level_count: mip_count,
                base_array_layer: desc.base_array_layer,
                array_layer_count: layer_count,
            })?,
            DeviceBackend::BareMetal(drv) => drv.create_image_view(&PalImageViewDesc {
                image: raw_image,
                format: resolved_format.to_pal(),
                dimension: dim.to_pal(),
                aspect,
                base_mip_level: desc.base_mip_level,
                mip_level_count: mip_count,
                base_array_layer: desc.base_array_layer,
                array_layer_count: layer_count,
            })?,
            DeviceBackend::Mock(mock) => mock.create_image_view(
                raw_image,
                resolved_format,
                desc.base_mip_level,
                desc.base_array_layer,
            ),
        };
        if let Some(core) = state.image_cores.iter_mut().find(|c| c.uid == parent_uid) {
            core.active_views = core.active_views.saturating_add(1);
        }
        let (mw, mh, _) = tex_desc.mip_extent(desc.base_mip_level);
        let (index, generation) = state.texture_views.insert(TextureViewRes {
            raw_view,
            parent_uid,
            parent_tex: desc.texture,
            resolved_format,
            base_mip: desc.base_mip_level,
            base_layer: desc.base_array_layer,
            mip_width: mw,
            mip_height: mh,
            swapchain_owned: false,
        })?;
        Ok(TextureViewId::from_parts(index, generation, self.device_id))
    }

    /// テクスチャビューを破棄要求します。
    pub fn try_destroy_texture_view(&self, id: TextureViewId) -> GpuResult<()> {
        let mut state = self.state.lock();
        let view = state
            .texture_views
            .get(id.index, id.generation, id.device_id)?;
        if view.swapchain_owned {
            return Err(GpuError::new(
                GpuErrorKind::SwapchainOwnedResource,
                "Swapchain 所有の TextureView は直接破棄できません",
            ));
        }
        state
            .texture_views
            .retire(id.index, id.generation, id.device_id)
    }

    /// サンプラーを作成します。
    pub fn try_create_sampler(&self, desc: &SamplerDescriptor) -> GpuResult<SamplerId> {
        let mut state = self.state.lock();
        let raw = match &state.backend {
            DeviceBackend::Vulkan(pal) => pal.create_sampler(&desc.to_pal())?,
            DeviceBackend::BareMetal(drv) => drv.create_sampler(&desc.to_pal())?,
            DeviceBackend::Mock(_) => 1,
        };
        let (index, generation) = state.samplers.insert(SamplerRes { raw })?;
        Ok(SamplerId::from_parts(index, generation, self.device_id))
    }

    /// サンプラーを破棄要求します。
    pub fn try_destroy_sampler(&self, id: SamplerId) -> GpuResult<()> {
        let mut state = self.state.lock();
        state.samplers.retire(id.index, id.generation, id.device_id)
    }

    /// Dynamic Rendering 対応 `RenderPipeline` を作成します。
    pub fn try_create_render_pipeline(
        &self,
        desc: &RenderPipelineDescriptor<'_>,
    ) -> GpuResult<RenderPipelineId> {
        let mut uses_dual_source = false;
        let mut pal_targets: Vec<PalColorTargetState> = Vec::new();
        if let Some(frag) = desc.fragment {
            if frag.targets.len() > 8
                || frag.targets.len() > self.capabilities.max_color_attachments as usize
            {
                return Err(GpuError::new(
                    GpuErrorKind::InvalidDescriptor,
                    "カラーアタッチメント数が上限を超過しています",
                ));
            }
            for t in frag.targets {
                if let Some(b) = t.blend
                    && b.uses_dual_source()
                {
                    uses_dual_source = true;
                }
                pal_targets.push(t.to_pal());
            }
        }
        if uses_dual_source {
            if !self.capabilities.dual_source_blending {
                return Err(GpuError::new(
                    GpuErrorKind::FeatureNotSupported,
                    "このアダプタは Dual-Source Blending 非対応です",
                ));
            }
            if pal_targets.len() > 1 {
                return Err(GpuError::new(
                    GpuErrorKind::InvalidDescriptor,
                    "Dual-Source Blending は MRT 枚数 1 以下でのみ利用できます",
                ));
            }
        }

        let mut state = self.state.lock();
        let vs_raw = state
            .shaders
            .get(
                desc.vertex.module.index,
                desc.vertex.module.generation,
                desc.vertex.module.device_id,
            )?
            .raw;
        let (fs_raw, fs_entry) = match desc.fragment {
            Some(f) => {
                let raw = state
                    .shaders
                    .get(f.module.index, f.module.generation, f.module.device_id)?
                    .raw;
                (Some(raw), String::from(f.entry_point))
            }
            None => (None, String::from("main")),
        };
        let mut set_layouts = Vec::with_capacity(desc.layouts.len());
        for l in desc.layouts {
            set_layouts.push(state.layouts.get(l.index, l.generation, l.device_id)?.raw);
        }
        let mut pal_vbs: Vec<PalVertexBufferLayout> = Vec::with_capacity(desc.vertex.buffers.len());
        for vb in desc.vertex.buffers {
            pal_vbs.push(PalVertexBufferLayout {
                binding: vb.binding,
                array_stride: vb.array_stride,
                step_mode: vb.step_mode.to_pal(),
                attributes: vb.attributes.iter().map(|a| a.to_pal()).collect(),
            });
        }
        let cache_raw = match desc.cache {
            Some(cid) => {
                state
                    .pipeline_caches
                    .get(cid.index, cid.generation, cid.device_id)?
                    .raw
            }
            None => 0,
        };
        let pal_desc = PalGraphicsPipelineDesc {
            set_layouts,
            push_constant_size: desc.push_constant_size,
            pipeline_cache: cache_raw,
            vertex_module: vs_raw,
            vertex_entry: String::from(desc.vertex.entry_point),
            vertex_buffers: pal_vbs,
            fragment_module: fs_raw,
            fragment_entry: fs_entry,
            color_targets: pal_targets,
            topology: desc.primitive.topology.to_pal(),
            cull_mode: desc.primitive.cull_mode.to_pal(),
            front_face: desc.primitive.front_face.to_pal(),
            depth_stencil: desc.depth_stencil.map(|d| d.to_pal()),
        };

        let (layout_raw, pipeline_raw) = match &state.backend {
            DeviceBackend::Vulkan(pal) => pal.create_graphics_pipeline(&pal_desc)?,
            DeviceBackend::BareMetal(drv) => {
                if drv.supports_graphics() {
                    drv.create_graphics_pipeline(&pal_desc)?
                } else {
                    (1, 1)
                }
            }
            DeviceBackend::Mock(_) => (1, 1),
        };
        let (index, generation) = state.render_pipelines.insert(RenderPipelineRes {
            layout_raw,
            pipeline_raw,
            push_constant_size: desc.push_constant_size,
        })?;
        Ok(RenderPipelineId::from_parts(
            index,
            generation,
            self.device_id,
        ))
    }

    /// Render パイプラインを破棄要求します。
    pub fn try_destroy_render_pipeline(&self, id: RenderPipelineId) -> GpuResult<()> {
        let mut state = self.state.lock();
        state
            .render_pipelines
            .retire(id.index, id.generation, id.device_id)
    }
}
