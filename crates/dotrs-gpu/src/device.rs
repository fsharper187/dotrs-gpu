use alloc::sync::Arc;
use alloc::vec::Vec;
use dotrs::System::Threading::Mutex;
use dotrs_gpu_pal::{BareMetalGpuDriver, PalDevice, PalMemoryType};

use crate::allocator::{
    AllocationDomain, DEFAULT_CHUNK_SIZE_BYTES, PoolChunk, SUBALLOC_THRESHOLD_BYTES, SubAllocation,
    TwoPathAllocator,
};
use crate::bindless::BindlessTableRes;
use crate::capabilities::{AdapterInfo, DeviceCapabilities, QueueRole};
use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::{HandlePool, SubmissionTicket, TextureId, TextureViewId};
use crate::mock::MockState;
use crate::pipeline_cache::PipelineCacheRes;
use crate::render_types::TextureFormat;
use crate::surface_registry::SurfaceRegistry;
use crate::texture::{TextureDescriptor, TextureLayout};
use crate::transfer::StagingPool;
use crate::types::{BufferUsage, MemoryLocation};

/// `device.try_resource_stats()` が返す診断テレメトリスナップショットです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct DeviceResourceStats {
    pub live_buffers: usize,
    pub live_textures: usize,
    pub live_texture_views: usize,
    pub live_samplers: usize,
    pub live_bind_groups: usize,
    pub live_bindless_tables: usize,
    pub live_pipelines: usize,
    pub live_pipeline_caches: usize,
    pub live_swapchains: usize,
    pub allocated_chunk_bytes: u64,
    pub used_suballocated_bytes: u64,
    pub dedicated_allocation_bytes: u64,
    pub staging_pool_bytes: u64,
    pub pending_deferred_destroys: usize,
    pub completed_ticket: SubmissionTicket,
    pub last_submitted_ticket: SubmissionTicket,
}

pub(crate) struct BufferRes {
    pub(crate) raw: u64,
    pub(crate) size: u64,
    pub(crate) usage: BufferUsage,
    pub(crate) alloc: Option<SubAllocation>,
}

pub(crate) struct ShaderRes {
    pub(crate) raw: u64,
}

pub(crate) struct LayoutRes {
    pub(crate) raw: u64,
}

pub(crate) struct BindGroupRes {
    pub(crate) pool_raw: u64,
    pub(crate) set_raw: u64,
    pub(crate) referenced_views: Vec<TextureViewId>,
}

pub(crate) struct PipelineRes {
    pub(crate) layout_raw: u64,
    pub(crate) pipeline_raw: u64,
    pub(crate) push_constant_size: u32,
}

pub(crate) struct RenderPipelineRes {
    pub(crate) layout_raw: u64,
    pub(crate) pipeline_raw: u64,
    pub(crate) push_constant_size: u32,
}

/// 親 `Texture` と子 `TextureView` の寿命を厳密順序で守る物理 Image コアです。
pub(crate) struct ImageCore {
    pub(crate) uid: u64,
    pub(crate) raw_image: u64,
    pub(crate) alloc: Option<SubAllocation>,
    pub(crate) active_views: u32,
    pub(crate) texture_retired: bool,
    pub(crate) last_ticket: SubmissionTicket,
    pub(crate) swapchain_owned: bool,
}

pub(crate) struct TextureRes {
    pub(crate) uid: u64,
    pub(crate) desc: TextureDescriptor,
    pub(crate) subresource_layouts: Vec<TextureLayout>,
    pub(crate) swapchain_owned: bool,
}

pub(crate) struct TextureViewRes {
    pub(crate) raw_view: u64,
    pub(crate) parent_uid: u64,
    pub(crate) parent_tex: TextureId,
    pub(crate) resolved_format: TextureFormat,
    pub(crate) base_mip: u32,
    pub(crate) base_layer: u32,
    pub(crate) mip_width: u32,
    pub(crate) mip_height: u32,
    pub(crate) swapchain_owned: bool,
}

pub(crate) struct SamplerRes {
    pub(crate) raw: u64,
}

pub(crate) struct QueryPoolRes {
    pub(crate) raw: u64,
    pub(crate) count: u32,
}

pub(crate) enum DeviceBackend {
    Vulkan(PalDevice),
    BareMetal(&'static dyn BareMetalGpuDriver),
    Mock(MockState),
}

pub(crate) struct DeviceState {
    pub(crate) backend: DeviceBackend,
    pub(crate) allocator: TwoPathAllocator,
    pub(crate) buffers: HandlePool<BufferRes>,
    pub(crate) shaders: HandlePool<ShaderRes>,
    pub(crate) layouts: HandlePool<LayoutRes>,
    pub(crate) bind_groups: HandlePool<BindGroupRes>,
    pub(crate) bindless_tables: HandlePool<BindlessTableRes>,
    pub(crate) pipelines: HandlePool<PipelineRes>,
    pub(crate) render_pipelines: HandlePool<RenderPipelineRes>,
    pub(crate) pipeline_caches: HandlePool<PipelineCacheRes>,
    pub(crate) textures: HandlePool<TextureRes>,
    pub(crate) texture_views: HandlePool<TextureViewRes>,
    pub(crate) samplers: HandlePool<SamplerRes>,
    pub(crate) image_cores: Vec<ImageCore>,
    pub(crate) next_image_uid: u64,
    pub(crate) queries: HandlePool<QueryPoolRes>,
    pub(crate) swapchains: HandlePool<crate::device_swapchain::SwapchainRes>,
    pub(crate) retired_swapchains: Vec<crate::device_swapchain::RetiredSwapchain>,
    pub(crate) staging_pool: StagingPool,
    pub(crate) surfaces: Arc<Mutex<SurfaceRegistry>>,
    pub(crate) last_ticket: u64,
}

/// 論理 GPU デバイスです（世代付きハンドル・親子遅延破棄・2 経路 2 ドメイン分離サブアロケータ内蔵）。
pub struct Device {
    pub(crate) device_id: u16,
    pub(crate) adapter_info: AdapterInfo,
    pub(crate) capabilities: DeviceCapabilities,
    pub(crate) min_storage_align: u64,
    pub(crate) min_uniform_align: u64,
    pub(crate) optimal_buffer_copy_offset_alignment: u64,
    pub(crate) timestamp_valid_bits: u32,
    pub(crate) state: Mutex<DeviceState>,
}

impl Device {
    #[allow(clippy::too_many_arguments)]
    fn new_with_backend(
        device_id: u16,
        adapter_info: AdapterInfo,
        capabilities: DeviceCapabilities,
        min_storage_align: u64,
        min_uniform_align: u64,
        optimal_buffer_copy_offset_alignment: u64,
        timestamp_valid_bits: u32,
        backend: DeviceBackend,
        surfaces: Arc<Mutex<SurfaceRegistry>>,
    ) -> Self {
        Self {
            device_id,
            adapter_info,
            capabilities,
            min_storage_align: min_storage_align.max(1),
            min_uniform_align: min_uniform_align.max(1),
            optimal_buffer_copy_offset_alignment: optimal_buffer_copy_offset_alignment.max(4),
            timestamp_valid_bits,
            state: Mutex::new(DeviceState {
                backend,
                allocator: TwoPathAllocator::new(),
                buffers: HandlePool::new(device_id),
                shaders: HandlePool::new(device_id),
                layouts: HandlePool::new(device_id),
                bind_groups: HandlePool::new(device_id),
                bindless_tables: HandlePool::new(device_id),
                pipelines: HandlePool::new(device_id),
                render_pipelines: HandlePool::new(device_id),
                pipeline_caches: HandlePool::new(device_id),
                textures: HandlePool::new(device_id),
                texture_views: HandlePool::new(device_id),
                samplers: HandlePool::new(device_id),
                image_cores: Vec::new(),
                next_image_uid: 1,
                queries: HandlePool::new(device_id),
                swapchains: HandlePool::new(device_id),
                retired_swapchains: Vec::new(),
                staging_pool: StagingPool::new(),
                surfaces,
                last_ticket: 0,
            }),
        }
    }

    pub(crate) fn from_vulkan(
        device_id: u16,
        adapter_info: AdapterInfo,
        pal: PalDevice,
        surfaces: Arc<Mutex<SurfaceRegistry>>,
    ) -> Self {
        let pc = pal.capabilities();
        let caps = DeviceCapabilities::from(pc);
        Self::new_with_backend(
            device_id,
            adapter_info,
            caps,
            pc.min_storage_buffer_offset_alignment,
            pc.min_uniform_buffer_offset_alignment,
            pc.optimal_buffer_copy_offset_alignment,
            pc.timestamp_valid_bits,
            DeviceBackend::Vulkan(pal),
            surfaces,
        )
    }

    pub(crate) fn from_bare_metal(
        device_id: u16,
        adapter_info: AdapterInfo,
        driver: &'static dyn BareMetalGpuDriver,
        surfaces: Arc<Mutex<SurfaceRegistry>>,
    ) -> Self {
        let caps = adapter_info.capabilities;
        Self::new_with_backend(
            device_id,
            adapter_info,
            caps,
            256,
            256,
            4,
            64,
            DeviceBackend::BareMetal(driver),
            surfaces,
        )
    }

    pub(crate) fn from_mock(
        device_id: u16,
        adapter_info: AdapterInfo,
        surfaces: Arc<Mutex<SurfaceRegistry>>,
    ) -> Self {
        let caps = adapter_info.capabilities;
        Self::new_with_backend(
            device_id,
            adapter_info,
            caps,
            256,
            256,
            4,
            64,
            DeviceBackend::Mock(MockState::new()),
            surfaces,
        )
    }

    /// アダプタ基本情報を返します。
    pub const fn adapter_info(&self) -> &AdapterInfo {
        &self.adapter_info
    }

    /// 実効機能・制限詳細を返します。
    pub const fn capabilities(&self) -> &DeviceCapabilities {
        &self.capabilities
    }

    /// 指定したキュー役割に割り当てられた実キューファミリ番号を返します。
    pub fn queue_family_index(&self, role: QueueRole) -> u32 {
        let state = self.state.lock();
        match &state.backend {
            DeviceBackend::Vulkan(pal) => pal.queue_family_index(role.to_pal()),
            _ => 0,
        }
    }

    /// 内部の `PalDevice` から要件適合メモリタイプを選定します。
    pub(crate) fn choose_memory_type(
        types: &[PalMemoryType],
        type_bits: u32,
        location: MemoryLocation,
    ) -> GpuResult<(u32, bool, bool)> {
        let required = match location {
            MemoryLocation::GpuOnly => PalMemoryType::DEVICE_LOCAL,
            MemoryLocation::CpuToGpu => PalMemoryType::HOST_VISIBLE | PalMemoryType::HOST_COHERENT,
            MemoryLocation::GpuToCpu => PalMemoryType::HOST_VISIBLE | PalMemoryType::HOST_COHERENT,
        };
        let preferred_extra = match location {
            MemoryLocation::GpuOnly => 0,
            MemoryLocation::CpuToGpu => PalMemoryType::DEVICE_LOCAL,
            MemoryLocation::GpuToCpu => PalMemoryType::HOST_CACHED,
        };
        let mut fallback: Option<(u32, bool, bool)> = None;
        for mt in types {
            if mt.index >= 32 || ((type_bits >> mt.index) & 1) == 0 {
                continue;
            }
            if (mt.property_flags & required) == required {
                let map_host = (mt.property_flags & PalMemoryType::HOST_VISIBLE) != 0;
                let coherent = (mt.property_flags & PalMemoryType::HOST_COHERENT) != 0;
                if preferred_extra == 0 || (mt.property_flags & preferred_extra) == preferred_extra
                {
                    return Ok((mt.index, map_host, coherent));
                }
                if fallback.is_none() {
                    fallback = Some((mt.index, map_host, coherent));
                }
            }
        }
        if let Some(fb) = fallback {
            return Ok(fb);
        }
        for mt in types {
            if mt.index >= 32 || ((type_bits >> mt.index) & 1) == 0 {
                continue;
            }
            let min_req = match location {
                MemoryLocation::GpuOnly => 0,
                MemoryLocation::CpuToGpu | MemoryLocation::GpuToCpu => PalMemoryType::HOST_VISIBLE,
            };
            if (mt.property_flags & min_req) == min_req {
                let map_host = (mt.property_flags & PalMemoryType::HOST_VISIBLE) != 0;
                let coherent = (mt.property_flags & PalMemoryType::HOST_COHERENT) != 0;
                return Ok((mt.index, map_host, coherent));
            }
        }
        Err(GpuError::new(
            GpuErrorKind::OutOfMemory,
            "適合する GPU メモリタイプが見つかりませんでした",
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn alloc_vulkan_backing(
        pal: &PalDevice,
        allocator: &mut TwoPathAllocator,
        req_size: u64,
        req_align: u64,
        type_bits: u32,
        location: MemoryLocation,
        domain: AllocationDomain,
        needs_bda: bool,
        dedicated: bool,
        extra_align: u64,
    ) -> GpuResult<SubAllocation> {
        let eff_bda = match domain {
            AllocationDomain::Linear => needs_bda,
            AllocationDomain::Optimal => false,
        };
        let (mem_idx, map_host, coherent) =
            Self::choose_memory_type(pal.memory_types(), type_bits, location)?;
        let align = req_align.max(extra_align).max(1);
        let use_dedicated = dedicated || req_size > SUBALLOC_THRESHOLD_BYTES;
        if use_dedicated {
            let chunk = pal.allocate_memory(req_size, mem_idx, eff_bda, map_host, coherent)?;
            return Ok(allocator.register_dedicated(chunk.handle, chunk.size, chunk.mapped));
        }
        if let Some(sub) = allocator.try_suballoc(mem_idx, domain, eff_bda, req_size, align) {
            return Ok(sub);
        }
        let chunk_size = DEFAULT_CHUNK_SIZE_BYTES.max(req_size.saturating_add(align));
        let chunk = pal.allocate_memory(chunk_size, mem_idx, eff_bda, map_host, coherent)?;
        allocator.register_chunk(PoolChunk::new(
            chunk.handle,
            chunk.size,
            mem_idx,
            domain,
            eff_bda,
            chunk.mapped,
        ));
        allocator
            .try_suballoc(mem_idx, domain, eff_bda, req_size, align)
            .ok_or_else(|| {
                GpuError::new(
                    GpuErrorKind::OutOfMemory,
                    "新規チャンクからのサブアロケーションに失敗しました",
                )
            })
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        let mut state = self.state.lock();
        if let DeviceBackend::Vulkan(pal) = &state.backend {
            let _ = pal.wait_idle();
        }
        let swapchains = state.swapchains.drain_all();
        let mut retired_swapchains = core::mem::take(&mut state.retired_swapchains);
        let render_pipelines = state.render_pipelines.drain_all();
        let pipelines = state.pipelines.drain_all();
        let pipeline_caches = state.pipeline_caches.drain_all();
        let bindless_tables = state.bindless_tables.drain_all();
        let bind_groups = state.bind_groups.drain_all();
        let layouts = state.layouts.drain_all();
        let shaders = state.shaders.drain_all();
        let samplers = state.samplers.drain_all();
        let views = state.texture_views.drain_all();
        let _textures = state.textures.drain_all();
        let image_cores = core::mem::take(&mut state.image_cores);
        let queries = state.queries.drain_all();
        let buffers = state.buffers.drain_all();
        let staging_chunks = state.staging_pool.drain_all();
        let memories = state.allocator.drain_all_memories();

        for sc in swapchains {
            if let Some(ret) = sc.into_retired(SubmissionTicket(0)) {
                retired_swapchains.push(ret);
            }
        }
        let DeviceState {
            backend, surfaces, ..
        } = &mut *state;
        // Swapchain 関連リソース（View -> Swapchain -> Semaphore -> Surface ref 解放）を厳格順で回収
        crate::device_swapchain::destroy_retired_swapchains_raw(
            backend,
            surfaces,
            retired_swapchains,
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
                for ic in image_cores {
                    if !ic.swapchain_owned {
                        pal.destroy_image(ic.raw_image);
                    }
                }
                for q in queries {
                    pal.destroy_query_pool(q.raw);
                }
                for b in buffers {
                    pal.destroy_buffer(b.raw);
                }
                for sc in staging_chunks {
                    pal.destroy_buffer(sc.raw_buffer);
                    if sc.memory != 0 {
                        pal.free_memory(sc.memory);
                    }
                }
                for m in memories {
                    pal.free_memory(m);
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
                for ic in image_cores {
                    if !ic.swapchain_owned {
                        let _ = drv.destroy_image(ic.raw_image);
                    }
                }
                for b in buffers {
                    let _ = drv.destroy_buffer(b.raw);
                }
                for sc in staging_chunks {
                    let _ = drv.destroy_buffer(sc.raw_buffer);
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
                for ic in image_cores {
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
                for sc in staging_chunks {
                    if sc.is_mock {
                        mock.destroy_buffer(sc.raw_buffer);
                    }
                }
            }
        }
    }
}
