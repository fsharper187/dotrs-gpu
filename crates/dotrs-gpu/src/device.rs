use dotrs::System::Threading::Mutex;
use dotrs_gpu_pal::{BareMetalGpuDriver, PalDevice, PalMemoryType};

use crate::allocator::{
    DEFAULT_CHUNK_SIZE_BYTES, PoolChunk, SUBALLOC_THRESHOLD_BYTES, SubAllocation, TwoPathAllocator,
};
use crate::capabilities::{AdapterInfo, DeviceCapabilities, QueueRole};
use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::HandlePool;
use crate::mock::MockState;
use crate::types::{BufferUsage, MemoryLocation};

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
}

pub(crate) struct PipelineRes {
    pub(crate) layout_raw: u64,
    pub(crate) pipeline_raw: u64,
    pub(crate) push_constant_size: u32,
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
    pub(crate) pipelines: HandlePool<PipelineRes>,
    pub(crate) queries: HandlePool<QueryPoolRes>,
    pub(crate) last_ticket: u64,
}

/// 論理 GPU デバイスです（世代付きハンドル・遅延破棄・2 経路サブアロケータ内蔵）。
pub struct Device {
    pub(crate) device_id: u16,
    pub(crate) adapter_info: AdapterInfo,
    pub(crate) capabilities: DeviceCapabilities,
    pub(crate) min_storage_align: u64,
    pub(crate) min_uniform_align: u64,
    pub(crate) timestamp_valid_bits: u32,
    pub(crate) state: Mutex<DeviceState>,
}

impl Device {
    fn new_with_backend(
        device_id: u16,
        adapter_info: AdapterInfo,
        capabilities: DeviceCapabilities,
        min_storage_align: u64,
        min_uniform_align: u64,
        timestamp_valid_bits: u32,
        backend: DeviceBackend,
    ) -> Self {
        Self {
            device_id,
            adapter_info,
            capabilities,
            min_storage_align: min_storage_align.max(1),
            min_uniform_align: min_uniform_align.max(1),
            timestamp_valid_bits,
            state: Mutex::new(DeviceState {
                backend,
                allocator: TwoPathAllocator::new(),
                buffers: HandlePool::new(device_id),
                shaders: HandlePool::new(device_id),
                layouts: HandlePool::new(device_id),
                bind_groups: HandlePool::new(device_id),
                pipelines: HandlePool::new(device_id),
                queries: HandlePool::new(device_id),
                last_ticket: 0,
            }),
        }
    }

    pub(crate) fn from_vulkan(device_id: u16, adapter_info: AdapterInfo, pal: PalDevice) -> Self {
        let pc = pal.capabilities();
        let caps = DeviceCapabilities::from(pc);
        Self::new_with_backend(
            device_id,
            adapter_info,
            caps,
            pc.min_storage_buffer_offset_alignment,
            pc.min_uniform_buffer_offset_alignment,
            pc.timestamp_valid_bits,
            DeviceBackend::Vulkan(pal),
        )
    }

    pub(crate) fn from_bare_metal(
        device_id: u16,
        adapter_info: AdapterInfo,
        driver: &'static dyn BareMetalGpuDriver,
    ) -> Self {
        let caps = adapter_info.capabilities;
        Self::new_with_backend(
            device_id,
            adapter_info,
            caps,
            256,
            256,
            64,
            DeviceBackend::BareMetal(driver),
        )
    }

    pub(crate) fn from_mock(device_id: u16, adapter_info: AdapterInfo) -> Self {
        let caps = adapter_info.capabilities;
        Self::new_with_backend(
            device_id,
            adapter_info,
            caps,
            256,
            256,
            64,
            DeviceBackend::Mock(MockState::new()),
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
        // Coherent 非搭載環境向けの最終フォールバック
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

    pub(crate) fn alloc_vulkan_backing(
        pal: &PalDevice,
        allocator: &mut crate::allocator::TwoPathAllocator,
        req_size: u64,
        req_align: u64,
        type_bits: u32,
        location: MemoryLocation,
        needs_bda: bool,
        dedicated: bool,
        extra_align: u64,
    ) -> GpuResult<SubAllocation> {
        let (mem_idx, map_host, coherent) =
            Self::choose_memory_type(pal.memory_types(), type_bits, location)?;
        let align = req_align.max(extra_align).max(1);
        let use_dedicated = dedicated || req_size > SUBALLOC_THRESHOLD_BYTES;
        if use_dedicated {
            let chunk = pal.allocate_memory(req_size, mem_idx, needs_bda, map_host, coherent)?;
            return Ok(allocator.register_dedicated(chunk.handle, chunk.size, chunk.mapped));
        }
        if let Some(sub) = allocator.try_suballoc(mem_idx, needs_bda, req_size, align) {
            return Ok(sub);
        }
        let chunk_size = DEFAULT_CHUNK_SIZE_BYTES.max(req_size.saturating_add(align));
        let chunk = pal.allocate_memory(chunk_size, mem_idx, needs_bda, map_host, coherent)?;
        allocator.register_chunk(PoolChunk::new(
            chunk.handle,
            chunk.size,
            mem_idx,
            needs_bda,
            chunk.mapped,
        ));
        allocator
            .try_suballoc(mem_idx, needs_bda, req_size, align)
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
        let pipelines = state.pipelines.drain_all();
        let bind_groups = state.bind_groups.drain_all();
        let layouts = state.layouts.drain_all();
        let shaders = state.shaders.drain_all();
        let queries = state.queries.drain_all();
        let buffers = state.buffers.drain_all();
        let memories = state.allocator.drain_all_memories();

        match &mut state.backend {
            DeviceBackend::Vulkan(pal) => {
                for p in pipelines {
                    pal.destroy_compute_pipeline(p.layout_raw, p.pipeline_raw);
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
                for q in queries {
                    pal.destroy_query_pool(q.raw);
                }
                for b in buffers {
                    pal.destroy_buffer(b.raw);
                }
                for m in memories {
                    pal.free_memory(m);
                }
            }
            DeviceBackend::BareMetal(drv) => {
                for s in shaders {
                    let _ = drv.destroy_shader(s.raw);
                }
                for b in buffers {
                    let _ = drv.destroy_buffer(b.raw);
                }
            }
            DeviceBackend::Mock(mock) => {
                for s in shaders {
                    mock.destroy_shader(s.raw);
                }
                for q in queries {
                    mock.destroy_query_pool(q.raw);
                }
                for b in buffers {
                    mock.destroy_buffer(b.raw);
                }
            }
        }
    }
}
