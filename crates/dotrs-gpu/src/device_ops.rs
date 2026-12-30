use alloc::vec::Vec;

use dotrs_gpu_pal::{PalBindingDesc, PalBufferDesc, PalDescriptorBindEntry};

use crate::allocator::AllocationDomain;

use crate::device::{
    BindGroupRes, BufferRes, Device, DeviceBackend, DeviceState, LayoutRes, PipelineRes,
    QueryPoolRes, ShaderRes,
};
use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::{
    BindGroupId, BindGroupLayoutId, BufferId, ComputePipelineId, GpuAddress, QueryPoolId,
    ShaderModuleId,
};
use crate::spirv::verify_words;
use crate::types::{
    BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor, BufferDescriptor, BufferUsage,
    ComputePipelineDescriptor,
};

impl Device {
    /// バッファを作成して世代付き `BufferId` を返します。
    pub fn try_create_buffer(&self, desc: &BufferDescriptor) -> GpuResult<BufferId> {
        if desc.size == 0 {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "バッファサイズは 1 バイト以上である必要があります",
            ));
        }
        let needs_bda = desc.usage.contains(BufferUsage::SHADER_DEVICE_ADDRESS);
        if needs_bda && !self.capabilities.buffer_device_address {
            return Err(GpuError::new(
                GpuErrorKind::UnsupportedPlatform,
                "このデバイスは Buffer Device Address に非対応です",
            ));
        }
        let mut state = self.state.lock();
        let extra_align = if desc.usage.contains(BufferUsage::STORAGE) {
            self.min_storage_align
        } else if desc.usage.contains(BufferUsage::UNIFORM) {
            self.min_uniform_align
        } else {
            1
        };
        let DeviceState {
            backend,
            allocator,
            buffers,
            ..
        } = &mut *state;

        let res = match backend {
            DeviceBackend::Vulkan(pal) => {
                let (raw, req_size, req_align, type_bits) = pal.create_buffer(PalBufferDesc {
                    size: desc.size,
                    usage: desc.usage.to_pal(),
                    concurrent_sharing: desc.concurrent_queue_sharing,
                })?;
                let sub = match Self::alloc_vulkan_backing(
                    pal,
                    allocator,
                    req_size,
                    req_align,
                    type_bits,
                    desc.location,
                    AllocationDomain::Linear,
                    needs_bda,
                    desc.dedicated,
                    extra_align,
                ) {
                    Ok(s) => s,
                    Err(e) => {
                        pal.destroy_buffer(raw);
                        return Err(e);
                    }
                };
                if let Err(e) = pal.bind_buffer_memory(raw, sub.memory, sub.offset) {
                    pal.destroy_buffer(raw);
                    if let Ok(Some(m)) = allocator.free(sub) {
                        pal.free_memory(m);
                    }
                    return Err(GpuError::from(e));
                }
                BufferRes {
                    raw,
                    size: desc.size,
                    usage: desc.usage,
                    alloc: Some(sub),
                }
            }
            DeviceBackend::BareMetal(drv) => {
                let raw = drv.create_buffer(desc.size, desc.usage.0)?;
                BufferRes {
                    raw,
                    size: desc.size,
                    usage: desc.usage,
                    alloc: None,
                }
            }
            DeviceBackend::Mock(mock) => {
                let (raw, _bda) = mock.create_buffer(*desc)?;
                BufferRes {
                    raw,
                    size: desc.size,
                    usage: desc.usage,
                    alloc: None,
                }
            }
        };
        let (index, generation) = buffers.insert(res)?;
        Ok(BufferId::from_parts(index, generation, self.device_id))
    }

    /// バッファを破棄要求します（即世代進行・GPU 完了後に遅延回収）。
    pub fn try_destroy_buffer(&self, id: BufferId) -> GpuResult<()> {
        let mut state = self.state.lock();
        state.buffers.retire(id.index, id.generation, id.device_id)
    }

    /// Host-Visible バッファの指定オフセットへバイト列を境界検査付きで書き込みます。
    pub fn try_write_buffer(&self, id: BufferId, offset: u64, data: &[u8]) -> GpuResult<()> {
        let end = offset.checked_add(data.len() as u64).ok_or_else(|| {
            GpuError::new(GpuErrorKind::OutOfBounds, "書き込みオフセットが溢れました")
        })?;
        let mut state = self.state.lock();
        let buf = state.buffers.get(id.index, id.generation, id.device_id)?;
        if end > buf.size {
            return Err(GpuError::new(
                GpuErrorKind::OutOfBounds,
                "バッファ書き込み範囲が境界外です",
            ));
        }
        let raw = buf.raw;
        let alloc = buf.alloc;
        match &mut state.backend {
            DeviceBackend::Vulkan(pal) => {
                let sub = alloc.ok_or_else(|| {
                    GpuError::new(GpuErrorKind::InvalidHandle, "メモリ割り当てがありません")
                })?;
                if !sub.mapped {
                    return Err(GpuError::new(
                        GpuErrorKind::InvalidDescriptor,
                        "GPU 専用バッファへは直接書き込めません",
                    ));
                }
                let abs_off = sub.offset.checked_add(offset).ok_or_else(|| {
                    GpuError::new(GpuErrorKind::OutOfBounds, "マップオフセットが溢れました")
                })?;
                Ok(pal.try_write_mapped_bytes(sub.memory, abs_off, data)?)
            }
            DeviceBackend::BareMetal(drv) => Ok(drv.write_buffer(raw, offset, data)?),
            DeviceBackend::Mock(mock) => mock.write_buffer(raw, offset, data),
        }
    }

    /// Host-Visible バッファの指定オフセットからバイト列を境界検査付きで読み出します。
    pub fn try_read_buffer(&self, id: BufferId, offset: u64, out: &mut [u8]) -> GpuResult<()> {
        let end = offset.checked_add(out.len() as u64).ok_or_else(|| {
            GpuError::new(GpuErrorKind::OutOfBounds, "読み取りオフセットが溢れました")
        })?;
        let state = self.state.lock();
        let buf = state.buffers.get(id.index, id.generation, id.device_id)?;
        if end > buf.size {
            return Err(GpuError::new(
                GpuErrorKind::OutOfBounds,
                "バッファ読み取り範囲が境界外です",
            ));
        }
        let raw = buf.raw;
        let alloc = buf.alloc;
        match &state.backend {
            DeviceBackend::Vulkan(pal) => {
                let sub = alloc.ok_or_else(|| {
                    GpuError::new(GpuErrorKind::InvalidHandle, "メモリ割り当てがありません")
                })?;
                if !sub.mapped {
                    return Err(GpuError::new(
                        GpuErrorKind::InvalidDescriptor,
                        "GPU 専用バッファからは直接読み取れません",
                    ));
                }
                let abs_off = sub.offset.checked_add(offset).ok_or_else(|| {
                    GpuError::new(GpuErrorKind::OutOfBounds, "マップオフセットが溢れました")
                })?;
                Ok(pal.try_read_mapped_bytes(sub.memory, abs_off, out)?)
            }
            DeviceBackend::BareMetal(drv) => Ok(drv.read_buffer(raw, offset, out)?),
            DeviceBackend::Mock(mock) => mock.read_buffer(raw, offset, out),
        }
    }

    /// BDA 対応バッファの 64-bit GPU 仮想アドレスを取得します。
    pub fn try_buffer_device_address(&self, id: BufferId) -> GpuResult<GpuAddress> {
        let state = self.state.lock();
        let buf = state.buffers.get(id.index, id.generation, id.device_id)?;
        if !buf.usage.contains(BufferUsage::SHADER_DEVICE_ADDRESS) {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "バッファに SHADER_DEVICE_ADDRESS 用途が必要です",
            ));
        }
        let raw = buf.raw;
        match &state.backend {
            DeviceBackend::Vulkan(pal) => Ok(GpuAddress(pal.buffer_device_address(raw)?)),
            DeviceBackend::Mock(mock) => Ok(GpuAddress(mock.buffer_device_address(raw)?)),
            DeviceBackend::BareMetal(_) => Err(GpuError::new(
                GpuErrorKind::UnsupportedPlatform,
                "BareMetalGpuDriver は BDA 未対応です",
            )),
        }
    }

    /// SPIR-V 構造検証を通過したワード列からシェーダモジュールを作成します。
    pub fn try_create_shader_module(&self, words: &[u32]) -> GpuResult<ShaderModuleId> {
        let _info = verify_words(words)?;
        let mut state = self.state.lock();
        let raw = match &mut state.backend {
            DeviceBackend::Vulkan(pal) => pal.create_shader_module(words)?,
            DeviceBackend::BareMetal(drv) => drv.create_shader(words)?,
            DeviceBackend::Mock(mock) => mock.create_shader(),
        };
        let (index, generation) = state.shaders.insert(ShaderRes { raw })?;
        Ok(ShaderModuleId::from_parts(
            index,
            generation,
            self.device_id,
        ))
    }

    /// シェーダモジュールを破棄要求します。
    pub fn try_destroy_shader_module(&self, id: ShaderModuleId) -> GpuResult<()> {
        let mut state = self.state.lock();
        state.shaders.retire(id.index, id.generation, id.device_id)
    }

    /// バインドグループレイアウトを作成します。
    pub fn try_create_bind_group_layout(
        &self,
        desc: &BindGroupLayoutDescriptor<'_>,
    ) -> GpuResult<BindGroupLayoutId> {
        let mut state = self.state.lock();
        let raw = match &state.backend {
            DeviceBackend::Vulkan(pal) => {
                let pal_bindings: Vec<PalBindingDesc> = desc
                    .entries
                    .iter()
                    .map(|e| PalBindingDesc {
                        binding: e.binding,
                        descriptor_type: e.descriptor_type.to_pal(),
                        count: e.count.max(1),
                        stage_flags: e.visibility.to_pal(),
                        binding_flags: e.flags.0,
                    })
                    .collect();
                pal.create_descriptor_set_layout(&pal_bindings)?
            }
            _ => 1,
        };
        let (index, generation) = state.layouts.insert(LayoutRes { raw })?;
        Ok(BindGroupLayoutId::from_parts(
            index,
            generation,
            self.device_id,
        ))
    }

    /// バインドグループレイアウトを破棄要求します。
    pub fn try_destroy_bind_group_layout(&self, id: BindGroupLayoutId) -> GpuResult<()> {
        let mut state = self.state.lock();
        state.layouts.retire(id.index, id.generation, id.device_id)
    }

    /// バインドグループを作成・更新します。
    pub fn try_create_bind_group(&self, desc: &BindGroupDescriptor<'_>) -> GpuResult<BindGroupId> {
        let mut state = self.state.lock();
        let layout_raw = state
            .layouts
            .get(
                desc.layout.index,
                desc.layout.generation,
                desc.layout.device_id,
            )?
            .raw;
        let mut entries = Vec::with_capacity(desc.entries.len());
        let mut referenced_views = Vec::new();
        for entry in desc.entries {
            match *entry {
                BindGroupEntry::Buffer {
                    binding,
                    descriptor_type,
                    buffer,
                    offset,
                    range,
                } => {
                    let b = state
                        .buffers
                        .get(buffer.index, buffer.generation, buffer.device_id)?;
                    let end = offset.checked_add(range).ok_or_else(|| {
                        GpuError::new(GpuErrorKind::OutOfBounds, "バインド範囲が溢れました")
                    })?;
                    if range == 0 || end > b.size {
                        return Err(GpuError::new(
                            GpuErrorKind::OutOfBounds,
                            "バインド範囲がバッファ境界外です",
                        ));
                    }
                    entries.push(PalDescriptorBindEntry::Buffer {
                        binding,
                        array_element: 0,
                        descriptor_type: descriptor_type.to_pal(),
                        buffer: b.raw,
                        offset,
                        range,
                    });
                }
                BindGroupEntry::SampledTexture {
                    binding,
                    view,
                    layout,
                } => {
                    let v = state
                        .texture_views
                        .get(view.index, view.generation, view.device_id)?;
                    let tex = state.textures.get(
                        v.parent_tex.index,
                        v.parent_tex.generation,
                        v.parent_tex.device_id,
                    )?;
                    if !tex
                        .desc
                        .usage
                        .contains(crate::texture::TextureUsage::TEXTURE_BINDING)
                    {
                        return Err(GpuError::new(
                            GpuErrorKind::InvalidDescriptor,
                            "SampledTexture には TEXTURE_BINDING 用途が必要です",
                        ));
                    }
                    referenced_views.push(view);
                    entries.push(PalDescriptorBindEntry::Image {
                        binding,
                        array_element: 0,
                        descriptor_type: dotrs_gpu_pal::PalDescriptorType::SampledImage,
                        image_view: v.raw_view,
                        layout: layout.to_pal(),
                        sampler: 0,
                    });
                }
                BindGroupEntry::StorageTexture { binding, view } => {
                    let v = state
                        .texture_views
                        .get(view.index, view.generation, view.device_id)?;
                    let tex = state.textures.get(
                        v.parent_tex.index,
                        v.parent_tex.generation,
                        v.parent_tex.device_id,
                    )?;
                    if !tex
                        .desc
                        .usage
                        .contains(crate::texture::TextureUsage::STORAGE_BINDING)
                    {
                        return Err(GpuError::new(
                            GpuErrorKind::InvalidDescriptor,
                            "StorageTexture には STORAGE_BINDING 用途が必要です",
                        ));
                    }
                    referenced_views.push(view);
                    entries.push(PalDescriptorBindEntry::Image {
                        binding,
                        array_element: 0,
                        descriptor_type: dotrs_gpu_pal::PalDescriptorType::StorageImage,
                        image_view: v.raw_view,
                        layout: dotrs_gpu_pal::PalImageLayout::General,
                        sampler: 0,
                    });
                }
                BindGroupEntry::Sampler { binding, sampler } => {
                    let s =
                        state
                            .samplers
                            .get(sampler.index, sampler.generation, sampler.device_id)?;
                    entries.push(PalDescriptorBindEntry::Sampler {
                        binding,
                        array_element: 0,
                        sampler: s.raw,
                    });
                }
                BindGroupEntry::CombinedImageSampler {
                    binding,
                    view,
                    sampler,
                    layout,
                } => {
                    let v = state
                        .texture_views
                        .get(view.index, view.generation, view.device_id)?;
                    let s =
                        state
                            .samplers
                            .get(sampler.index, sampler.generation, sampler.device_id)?;
                    referenced_views.push(view);
                    entries.push(PalDescriptorBindEntry::Image {
                        binding,
                        array_element: 0,
                        descriptor_type: dotrs_gpu_pal::PalDescriptorType::CombinedImageSampler,
                        image_view: v.raw_view,
                        layout: layout.to_pal(),
                        sampler: s.raw,
                    });
                }
            }
        }
        let (pool_raw, set_raw) = match &state.backend {
            DeviceBackend::Vulkan(pal) => {
                pal.create_descriptor_pool_and_set_ex(layout_raw, &entries)?
            }
            _ => (1, 1),
        };
        let (index, generation) = state.bind_groups.insert(BindGroupRes {
            pool_raw,
            set_raw,
            referenced_views,
        })?;
        Ok(BindGroupId::from_parts(index, generation, self.device_id))
    }

    /// バインドグループを破棄要求します。
    pub fn try_destroy_bind_group(&self, id: BindGroupId) -> GpuResult<()> {
        let mut state = self.state.lock();
        state
            .bind_groups
            .retire(id.index, id.generation, id.device_id)
    }

    /// Compute パイプラインを作成します。
    pub fn try_create_compute_pipeline(
        &self,
        desc: &ComputePipelineDescriptor<'_>,
    ) -> GpuResult<ComputePipelineId> {
        let mut state = self.state.lock();
        let shader_raw = state
            .shaders
            .get(
                desc.shader.index,
                desc.shader.generation,
                desc.shader.device_id,
            )?
            .raw;
        let mut set_layouts = Vec::with_capacity(desc.layouts.len());
        for l in desc.layouts {
            let lr = state.layouts.get(l.index, l.generation, l.device_id)?;
            set_layouts.push(lr.raw);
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
        let (layout_raw, pipeline_raw) = match &state.backend {
            DeviceBackend::Vulkan(pal) => pal.create_compute_pipeline_cached(
                &set_layouts,
                desc.push_constant_size,
                shader_raw,
                desc.entry_point,
                cache_raw,
            )?,
            _ => (1, 1),
        };
        let (index, generation) = state.pipelines.insert(PipelineRes {
            layout_raw,
            pipeline_raw,
            push_constant_size: desc.push_constant_size,
        })?;
        Ok(ComputePipelineId::from_parts(
            index,
            generation,
            self.device_id,
        ))
    }

    /// Compute パイプラインを破棄要求します。
    pub fn try_destroy_compute_pipeline(&self, id: ComputePipelineId) -> GpuResult<()> {
        let mut state = self.state.lock();
        state
            .pipelines
            .retire(id.index, id.generation, id.device_id)
    }

    /// タイムスタンプクエリプールを作成します。
    pub fn try_create_query_pool(&self, count: u32) -> GpuResult<QueryPoolId> {
        if count == 0 {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "クエリ数は 1 以上である必要があります",
            ));
        }
        let mut state = self.state.lock();
        let raw = match &mut state.backend {
            DeviceBackend::Vulkan(pal) => pal.create_query_pool(count)?,
            DeviceBackend::Mock(mock) => mock.create_query_pool(count),
            DeviceBackend::BareMetal(_) => 1,
        };
        let (index, generation) = state.queries.insert(QueryPoolRes { raw, count })?;
        Ok(QueryPoolId::from_parts(index, generation, self.device_id))
    }

    /// クエリプールを破棄要求します。
    pub fn try_destroy_query_pool(&self, id: QueryPoolId) -> GpuResult<()> {
        let mut state = self.state.lock();
        state.queries.retire(id.index, id.generation, id.device_id)
    }

    /// タイムスタンプ結果（raw ticks および経過ナノ秒）を読み取ります。
    pub fn try_read_timestamps_nanos(
        &self,
        id: QueryPoolId,
        first_query: u32,
        query_count: u32,
    ) -> GpuResult<Vec<f64>> {
        let state = self.state.lock();
        let qp = state.queries.get(id.index, id.generation, id.device_id)?;
        let end = first_query
            .checked_add(query_count)
            .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfBounds, "クエリ範囲が溢れました"))?;
        if end > qp.count {
            return Err(GpuError::new(
                GpuErrorKind::OutOfBounds,
                "クエリ読み取り範囲がプールサイズを超えています",
            ));
        }
        let raw_ticks = match &state.backend {
            DeviceBackend::Vulkan(pal) => {
                pal.read_query_results_u64(qp.raw, first_query, query_count)?
            }
            DeviceBackend::Mock(mock) => {
                mock.read_query_results(qp.raw, first_query, query_count)?
            }
            DeviceBackend::BareMetal(_) => alloc::vec![0u64; query_count as usize],
        };
        let mask = if self.timestamp_valid_bits == 0 || self.timestamp_valid_bits >= 64 {
            u64::MAX
        } else {
            (1u64 << self.timestamp_valid_bits).saturating_sub(1)
        };
        let half_range = if self.timestamp_valid_bits == 0 || self.timestamp_valid_bits >= 64 {
            1u64 << 63
        } else {
            1u64 << self.timestamp_valid_bits.saturating_sub(1)
        };
        let period = self.capabilities.timestamp_period_nanos.max(0.0) as f64;
        let first_val = raw_ticks.first().copied().unwrap_or(0) & mask;
        Ok(raw_ticks
            .iter()
            .map(|&v| {
                let cur = v & mask;
                let delta = if cur >= first_val {
                    cur.saturating_sub(first_val)
                } else if self.timestamp_valid_bits > 0 && self.timestamp_valid_bits < 64 {
                    let wrapped = cur.wrapping_sub(first_val) & mask;
                    if wrapped < half_range { wrapped } else { 0 }
                } else {
                    0
                };
                (delta as f64) * period
            })
            .collect())
    }
}
