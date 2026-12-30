use alloc::vec::Vec;

use dotrs_gpu_pal::{BareMetalGpuDriver, PalInstance};

use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::{HandlePool, SurfaceId};
use crate::surface::SurfaceHandle;

pub(crate) enum SurfaceBackendRef {
    Vulkan(PalInstance),
    BareMetal(&'static dyn BareMetalGpuDriver),
    Mock,
}

pub(crate) struct SurfaceCore {
    pub(crate) uid: u64,
    pub(crate) raw_surface: u64,
    pub(crate) handle: SurfaceHandle,
    pub(crate) active_swapchain_count: u32,
    pub(crate) surface_retired: bool,
}

pub(crate) struct SurfaceEntry {
    pub(crate) uid: u64,
}

/// 親 `Surface` と子 `VkSwapchainKHR`（遅延 GC 待機中を含む）の破棄順序を守る管理テーブルです。
pub(crate) struct SurfaceRegistry {
    backend: SurfaceBackendRef,
    pool: HandlePool<SurfaceEntry>,
    cores: Vec<SurfaceCore>,
    next_uid: u64,
}

impl SurfaceRegistry {
    pub(crate) const fn new(instance_id: u16, backend: SurfaceBackendRef) -> Self {
        Self {
            backend,
            pool: HandlePool::new(instance_id),
            cores: Vec::new(),
            next_uid: 1,
        }
    }

    pub(crate) fn create_surface(
        &mut self,
        instance_id: u16,
        handle: SurfaceHandle,
    ) -> GpuResult<SurfaceId> {
        handle.validate()?;
        let raw_surface = match &self.backend {
            SurfaceBackendRef::Vulkan(pal) => pal.try_create_surface(handle.to_pal())?,
            SurfaceBackendRef::BareMetal(drv) => {
                if !drv.supports_surface() {
                    return Err(GpuError::new(
                        GpuErrorKind::SurfaceNotSupported,
                        "この BareMetalGpuDriver は Surface 非対応です",
                    ));
                }
                match handle {
                    SurfaceHandle::BareMetal {
                        display_id,
                        framebuffer_token,
                    } => drv.create_surface(display_id, framebuffer_token)?,
                    _ => {
                        return Err(GpuError::new(
                            GpuErrorKind::UnsupportedPlatform,
                            "BareMetal バックエンドでは SurfaceHandle::BareMetal を指定してください",
                        ));
                    }
                }
            }
            SurfaceBackendRef::Mock => self.next_uid,
        };
        let uid = self.next_uid;
        self.next_uid = self.next_uid.saturating_add(1);
        self.cores.push(SurfaceCore {
            uid,
            raw_surface,
            handle,
            active_swapchain_count: 0,
            surface_retired: false,
        });
        let (index, generation) = self.pool.insert(SurfaceEntry { uid })?;
        Ok(SurfaceId::from_parts(index, generation, instance_id))
    }

    pub(crate) fn lookup_active(&self, id: SurfaceId) -> GpuResult<(u64, u64, SurfaceHandle)> {
        let entry = self.pool.get(id.index, id.generation, id.device_id)?;
        let core = self
            .cores
            .iter()
            .find(|c| c.uid == entry.uid && !c.surface_retired)
            .ok_or_else(|| {
                GpuError::new(
                    GpuErrorKind::StaleHandle,
                    "すでに破棄要求済みの Surface です",
                )
            })?;
        Ok((core.uid, core.raw_surface, core.handle))
    }

    pub(crate) fn add_swapchain_ref(&mut self, surface_uid: u64) -> GpuResult<()> {
        let core = self
            .cores
            .iter_mut()
            .find(|c| c.uid == surface_uid && !c.surface_retired)
            .ok_or_else(|| {
                GpuError::new(
                    GpuErrorKind::StaleHandle,
                    "Swapchain 参照追加対象の Surface が破棄済みです",
                )
            })?;
        core.active_swapchain_count = core.active_swapchain_count.saturating_add(1);
        Ok(())
    }

    /// 子 Swapchain が物理破棄された後に呼び出し、必要なら保留中の親 Surface を破棄します。
    pub(crate) fn release_swapchain_ref(&mut self, surface_uid: u64) {
        let mut destroy_raw: Option<u64> = None;
        if let Some(pos) = self.cores.iter().position(|c| c.uid == surface_uid)
            && let Some(core) = self.cores.get_mut(pos)
        {
            core.active_swapchain_count = core.active_swapchain_count.saturating_sub(1);
            if core.surface_retired && core.active_swapchain_count == 0 {
                let removed = self.cores.swap_remove(pos);
                destroy_raw = Some(removed.raw_surface);
            }
        }
        if let Some(raw) = destroy_raw {
            self.destroy_raw_surface(raw);
        }
    }

    /// Surface の世代を即座に進め、子 Swapchain 参照が 0 件になった時点で物理破棄します。
    pub(crate) fn destroy_surface(&mut self, id: SurfaceId) -> GpuResult<()> {
        let uid = self.pool.get(id.index, id.generation, id.device_id)?.uid;
        self.pool.retire(id.index, id.generation, id.device_id)?;
        let _ = self
            .pool
            .drain_completed(crate::handle::SubmissionTicket(u64::MAX));
        let mut destroy_raw: Option<u64> = None;
        if let Some(pos) = self.cores.iter().position(|c| c.uid == uid)
            && let Some(core) = self.cores.get_mut(pos)
        {
            core.surface_retired = true;
            if core.active_swapchain_count == 0 {
                let removed = self.cores.swap_remove(pos);
                destroy_raw = Some(removed.raw_surface);
            }
        }
        if let Some(raw) = destroy_raw {
            self.destroy_raw_surface(raw);
        }
        Ok(())
    }

    pub(crate) fn pending_retired_surface_count(&self) -> usize {
        self.cores
            .iter()
            .filter(|c| c.surface_retired && c.active_swapchain_count > 0)
            .count()
    }

    fn destroy_raw_surface(&self, raw: u64) {
        match &self.backend {
            SurfaceBackendRef::Vulkan(pal) => pal.destroy_surface(raw),
            SurfaceBackendRef::BareMetal(drv) => {
                let _ = drv.destroy_surface(raw);
            }
            SurfaceBackendRef::Mock => {}
        }
    }
}

impl Drop for SurfaceRegistry {
    fn drop(&mut self) {
        let remaining = core::mem::take(&mut self.cores);
        for c in remaining {
            self.destroy_raw_surface(c.raw_surface);
        }
    }
}
