use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use dotrs::System::Threading::Mutex;

use crate::device::{Device, DeviceBackend, DeviceState};
use crate::device_swapchain_util::{
    build_swapchain_resources, mock_surface_capabilities, retire_swapchain_image_handles,
};
use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::{SubmissionTicket, SurfaceId, SwapchainId, TextureId, TextureViewId};
use crate::render_types::TextureFormat;
use crate::surface::{
    CompositeAlpha, MockSwapchainStatus, PresentMode, ReconfigureOutcome, SurfaceCapabilities,
    SurfaceFormatPreference, SwapchainDescriptor,
};
use crate::surface_registry::SurfaceRegistry;
use crate::texture::TextureUsage;

pub(crate) const MAX_RETIRED_GENERATIONS_PER_SWAPCHAIN: usize = 2;

pub(crate) struct SwapchainImageEntry {
    pub(crate) texture: TextureId,
    pub(crate) view: TextureViewId,
    pub(crate) image_uid: u64,
    pub(crate) raw_view: u64,
    pub(crate) raw_image: u64,
    pub(crate) present_semaphore: u64,
}

pub(crate) struct ActiveAcquiredFrame {
    pub(crate) image_index: u32,
    pub(crate) frame_slot: u32,
    pub(crate) epoch: u64,
}

pub(crate) struct RetiredSwapchain {
    pub(crate) owner_uid: u64,
    pub(crate) ticket: SubmissionTicket,
    pub(crate) surface_uid: u64,
    pub(crate) raw_swapchain: u64,
    pub(crate) raw_views: Vec<u64>,
    pub(crate) raw_images: Vec<u64>,
    pub(crate) present_semaphores: Vec<u64>,
    pub(crate) acquire_semaphores: Vec<u64>,
}

pub(crate) struct SwapchainRes {
    pub(crate) uid: u64,
    pub(crate) surface_uid: u64,
    pub(crate) raw_surface: u64,
    pub(crate) raw_swapchain: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: TextureFormat,
    pub(crate) color_space: i32,
    pub(crate) format_preference: SurfaceFormatPreference,
    pub(crate) present_mode: PresentMode,
    pub(crate) desired_image_count: u32,
    pub(crate) frames_in_flight: u32,
    pub(crate) extra_usage: TextureUsage,
    pub(crate) composite_alpha: CompositeAlpha,
    pub(crate) minimized: bool,
    pub(crate) epoch: u64,
    pub(crate) frame_slot: u32,
    pub(crate) acquire_semaphores: Vec<u64>,
    pub(crate) in_flight_tickets: Vec<SubmissionTicket>,
    pub(crate) images: Vec<SwapchainImageEntry>,
    pub(crate) active_acquired: Option<ActiveAcquiredFrame>,
    pub(crate) mock_injected: Option<MockSwapchainStatus>,
    pub(crate) mock_present_count: u64,
    pub(crate) mock_last_pixel: [u8; 4],
}

impl SwapchainRes {
    pub(crate) fn max_in_flight_ticket(&self) -> SubmissionTicket {
        let mut best = SubmissionTicket(0);
        for &t in &self.in_flight_tickets {
            if t > best {
                best = t;
            }
        }
        best
    }

    pub(crate) fn into_retired(
        mut self,
        extra_ticket: SubmissionTicket,
    ) -> Option<RetiredSwapchain> {
        let mut ticket = self.max_in_flight_ticket();
        if extra_ticket > ticket {
            ticket = extra_ticket;
        }
        if self.raw_swapchain == 0 && self.images.is_empty() && self.acquire_semaphores.is_empty() {
            return None;
        }
        let mut raw_views = Vec::with_capacity(self.images.len());
        let mut raw_images = Vec::with_capacity(self.images.len());
        let mut present_semaphores = Vec::with_capacity(self.images.len());
        for img in self.images.drain(..) {
            raw_views.push(img.raw_view);
            raw_images.push(img.raw_image);
            present_semaphores.push(img.present_semaphore);
        }
        Some(RetiredSwapchain {
            owner_uid: self.uid,
            ticket,
            surface_uid: self.surface_uid,
            raw_swapchain: self.raw_swapchain,
            raw_views,
            raw_images,
            present_semaphores,
            acquire_semaphores: core::mem::take(&mut self.acquire_semaphores),
        })
    }
}

/// 退職済み Swapchain 群を `ImageView -> Swapchain -> Semaphore -> Surface参照解放` 順で破棄します。
pub(crate) fn destroy_retired_swapchains_raw(
    backend: &mut DeviceBackend,
    surfaces: &Arc<Mutex<SurfaceRegistry>>,
    retired: Vec<RetiredSwapchain>,
) {
    if retired.is_empty() {
        return;
    }
    let mut release_uids: Vec<u64> = Vec::new();
    match backend {
        DeviceBackend::Vulkan(pal) => {
            for rs in retired {
                for v in rs.raw_views {
                    pal.destroy_image_view(v);
                }
                if rs.raw_swapchain != 0 {
                    pal.destroy_swapchain(rs.raw_swapchain);
                    release_uids.push(rs.surface_uid);
                }
                for s in rs.present_semaphores {
                    pal.destroy_binary_semaphore(s);
                }
                for s in rs.acquire_semaphores {
                    pal.destroy_binary_semaphore(s);
                }
            }
        }
        DeviceBackend::BareMetal(drv) => {
            for rs in retired {
                for v in rs.raw_views {
                    let _ = drv.destroy_image_view(v);
                }
                if rs.raw_swapchain != 0 {
                    let _ = drv.destroy_swapchain(rs.raw_swapchain);
                    release_uids.push(rs.surface_uid);
                }
            }
        }
        DeviceBackend::Mock(mock) => {
            for rs in retired {
                for v in rs.raw_views {
                    mock.destroy_image_view(v);
                }
                for img in rs.raw_images {
                    mock.destroy_image(img);
                }
                if rs.raw_swapchain != 0 {
                    release_uids.push(rs.surface_uid);
                }
            }
        }
    }
    if !release_uids.is_empty() {
        let mut reg = surfaces.lock();
        for uid in release_uids {
            reg.release_swapchain_ref(uid);
        }
    }
}

fn consume_active_acquire(state: &mut DeviceState, id: SwapchainId) -> GpuResult<SubmissionTicket> {
    let mut tmp_slot = 0usize;
    let mut tmp_sem = 0u64;
    let had_acq = {
        let s = state
            .swapchains
            .get_mut(id.index, id.generation, id.device_id)?;
        if let Some(a) = s.active_acquired.take() {
            tmp_slot = a.frame_slot as usize;
            tmp_sem = s.acquire_semaphores.get(tmp_slot).copied().unwrap_or(0);
            true
        } else {
            false
        }
    };
    if !had_acq {
        return Ok(SubmissionTicket(0));
    }
    let tk = match &state.backend {
        DeviceBackend::Vulkan(pal) => {
            if tmp_sem != 0 {
                SubmissionTicket(pal.consume_acquire_semaphore(tmp_sem)?)
            } else {
                SubmissionTicket(0)
            }
        }
        DeviceBackend::Mock(mock) => SubmissionTicket(mock.last_ticket),
        DeviceBackend::BareMetal(_) => SubmissionTicket(state.last_ticket),
    };
    if let Ok(s) = state
        .swapchains
        .get_mut(id.index, id.generation, id.device_id)
    {
        if let Some(slot_t) = s.in_flight_tickets.get_mut(tmp_slot)
            && tk > *slot_t
        {
            *slot_t = tk;
        }
        s.frame_slot = (tmp_slot as u32).saturating_add(1) % s.frames_in_flight.max(1);
    }
    Ok(tk)
}

impl Device {
    /// 指定サーフェスの機能・対応フォーマット・`PresentMode` 一覧を取得します。
    pub fn try_surface_capabilities(
        &self,
        surface_id: SurfaceId,
    ) -> GpuResult<SurfaceCapabilities> {
        let state = self.state.lock();
        let (_uid, raw_surface, _handle) = {
            let reg = state.surfaces.lock();
            reg.lookup_active(surface_id)?
        };
        match &state.backend {
            DeviceBackend::Vulkan(pal) => Ok(SurfaceCapabilities::from_pal(
                &pal.surface_capabilities(raw_surface)?,
            )),
            DeviceBackend::BareMetal(drv) => Ok(SurfaceCapabilities::from_pal(
                &drv.surface_capabilities(raw_surface)?,
            )),
            DeviceBackend::Mock(_) => Ok(mock_surface_capabilities(64, 64)),
        }
    }

    /// サーフェスから Swapchain を作成し世代付き `SwapchainId` を返します。
    pub fn try_create_swapchain(&self, desc: &SwapchainDescriptor) -> GpuResult<SwapchainId> {
        if desc.frames_in_flight == 0 || desc.frames_in_flight > 4 {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "frames_in_flight は 1..=4 の範囲である必要があります",
            ));
        }
        let mut state = self.state.lock();
        let (surface_uid, raw_surface, _handle) = {
            let reg = state.surfaces.lock();
            reg.lookup_active(desc.surface)?
        };
        let mut acquire_semaphores = Vec::with_capacity(desc.frames_in_flight as usize);
        if let DeviceBackend::Vulkan(pal) = &state.backend {
            for _ in 0..desc.frames_in_flight {
                acquire_semaphores.push(pal.create_binary_semaphore()?);
            }
        } else {
            acquire_semaphores.resize(desc.frames_in_flight as usize, 0);
        }

        let built = match build_swapchain_resources(
            &mut state,
            self.device_id,
            raw_surface,
            surface_uid,
            desc.width,
            desc.height,
            desc.format_preference,
            desc.present_mode,
            desc.desired_image_count,
            desc.extra_usage,
            desc.composite_alpha,
            0,
        ) {
            Ok(b) => b,
            Err(e) => {
                if let DeviceBackend::Vulkan(pal) = &state.backend {
                    for s in acquire_semaphores {
                        pal.destroy_binary_semaphore(s);
                    }
                }
                return Err(e);
            }
        };

        let uid = state.next_image_uid;
        state.next_image_uid = state.next_image_uid.saturating_add(1);
        let (raw_swp, w, h, fmt, cs, imgs, minimized) = match built {
            Some(b) => (
                b.raw_swapchain,
                b.width,
                b.height,
                b.format,
                b.color_space,
                b.images,
                false,
            ),
            None => (0, 0, 0, TextureFormat::Bgra8Unorm, 0, Vec::new(), true),
        };
        let swp_res = SwapchainRes {
            uid,
            surface_uid,
            raw_surface,
            raw_swapchain: raw_swp,
            width: w,
            height: h,
            format: fmt,
            color_space: cs,
            format_preference: desc.format_preference,
            present_mode: desc.present_mode,
            desired_image_count: desc.desired_image_count,
            frames_in_flight: desc.frames_in_flight,
            extra_usage: desc.extra_usage,
            composite_alpha: desc.composite_alpha,
            minimized,
            epoch: 1,
            frame_slot: 0,
            acquire_semaphores,
            in_flight_tickets: vec![SubmissionTicket(0); desc.frames_in_flight as usize],
            images: imgs,
            active_acquired: None,
            mock_injected: None,
            mock_present_count: 0,
            mock_last_pixel: [0; 4],
        };
        let (index, generation) = state.swapchains.insert(swp_res)?;
        Ok(SwapchainId::from_parts(index, generation, self.device_id))
    }

    /// 現行 Swapchain のフォーマットを返します。
    pub fn try_swapchain_format(&self, id: SwapchainId) -> GpuResult<TextureFormat> {
        let state = self.state.lock();
        Ok(state
            .swapchains
            .get(id.index, id.generation, id.device_id)?
            .format)
    }

    /// 現行 Swapchain の論理サイズ `(width, height)` を返します。
    pub fn try_swapchain_extent(&self, id: SwapchainId) -> GpuResult<(u32, u32)> {
        let state = self.state.lock();
        let s = state
            .swapchains
            .get(id.index, id.generation, id.device_id)?;
        Ok((s.width, s.height))
    }

    /// `vkDeviceWaitIdle` を呼ばずに `oldSwapchain` 引き継ぎでリサイズ／最小化遷移を実行します。
    pub fn try_reconfigure_swapchain(
        &self,
        id: SwapchainId,
        new_width: u32,
        new_height: u32,
    ) -> GpuResult<ReconfigureOutcome> {
        let wait_oldest: Option<SubmissionTicket> = {
            let state = self.state.lock();
            let owner_uid = state
                .swapchains
                .get(id.index, id.generation, id.device_id)?
                .uid;
            let count = state
                .retired_swapchains
                .iter()
                .filter(|r| r.owner_uid == owner_uid)
                .count();
            if count >= MAX_RETIRED_GENERATIONS_PER_SWAPCHAIN {
                state
                    .retired_swapchains
                    .iter()
                    .filter(|r| r.owner_uid == owner_uid)
                    .map(|r| r.ticket)
                    .min()
            } else {
                None
            }
        };
        if let Some(oldest) = wait_oldest {
            let _ = self.try_wait(oldest, 5_000_000_000)?;
        }

        let mut state = self.state.lock();
        let (owner_uid, surface_uid, raw_surface, old_raw, pref, pmode, dimg, extra, alpha) = {
            let s = state
                .swapchains
                .get(id.index, id.generation, id.device_id)?;
            (
                s.uid,
                s.surface_uid,
                s.raw_surface,
                s.raw_swapchain,
                s.format_preference,
                s.present_mode,
                s.desired_image_count,
                s.extra_usage,
                s.composite_alpha,
            )
        };
        let aborted_ticket = consume_active_acquire(&mut state, id)?;
        let built = build_swapchain_resources(
            &mut state,
            self.device_id,
            raw_surface,
            surface_uid,
            new_width,
            new_height,
            pref,
            pmode,
            dimg,
            extra,
            alpha,
            old_raw,
        )?;

        let (drained, outcome) = {
            let s = state
                .swapchains
                .get_mut(id.index, id.generation, id.device_id)?;
            let ticket = s.max_in_flight_ticket().max(aborted_ticket);
            let drained = core::mem::take(&mut s.images);
            let old_swp = s.raw_swapchain;
            s.epoch = s.epoch.saturating_add(1);
            let outcome = match built {
                Some(b) => {
                    s.raw_swapchain = b.raw_swapchain;
                    s.width = b.width;
                    s.height = b.height;
                    s.format = b.format;
                    s.color_space = b.color_space;
                    s.images = b.images;
                    s.minimized = false;
                    if old_swp != 0 || !drained.is_empty() {
                        state.retired_swapchains.push(RetiredSwapchain {
                            owner_uid,
                            ticket,
                            surface_uid,
                            raw_swapchain: old_swp,
                            raw_views: drained.iter().map(|i| i.raw_view).collect(),
                            raw_images: drained.iter().map(|i| i.raw_image).collect(),
                            present_semaphores: drained
                                .iter()
                                .map(|i| i.present_semaphore)
                                .collect(),
                            acquire_semaphores: Vec::new(),
                        });
                    }
                    ReconfigureOutcome::Ready {
                        width: b.width,
                        height: b.height,
                        format: b.format,
                    }
                }
                None => {
                    // 0x0 最小化では vkCreateSwapchainKHR が呼ばれていないため、
                    // old_swp は未 Retire として s.raw_swapchain に保持し、復帰時に oldSwapchain へ引き継ぐ。
                    s.width = 0;
                    s.height = 0;
                    s.minimized = true;
                    if !drained.is_empty() {
                        state.retired_swapchains.push(RetiredSwapchain {
                            owner_uid,
                            ticket,
                            surface_uid,
                            raw_swapchain: 0,
                            raw_views: drained.iter().map(|i| i.raw_view).collect(),
                            raw_images: drained.iter().map(|i| i.raw_image).collect(),
                            present_semaphores: drained
                                .iter()
                                .map(|i| i.present_semaphore)
                                .collect(),
                            acquire_semaphores: Vec::new(),
                        });
                    }
                    ReconfigureOutcome::Minimized
                }
            };
            (drained, outcome)
        };
        retire_swapchain_image_handles(&mut state, &drained);
        Ok(outcome)
    }

    /// Swapchain を破棄要求します（旧リソースと親 Surface 参照は Timeline 完了後に回収）。
    pub fn try_destroy_swapchain(&self, id: SwapchainId) -> GpuResult<()> {
        let mut state = self.state.lock();
        let aborted_ticket = consume_active_acquire(&mut state, id)?;
        let (ret, drained_imgs) = {
            let s = state
                .swapchains
                .get_mut(id.index, id.generation, id.device_id)?;
            let imgs: Vec<SwapchainImageEntry> = s.images.drain(..).collect();
            let ret = RetiredSwapchain {
                owner_uid: s.uid,
                ticket: s.max_in_flight_ticket().max(aborted_ticket),
                surface_uid: s.surface_uid,
                raw_swapchain: s.raw_swapchain,
                raw_views: imgs.iter().map(|i| i.raw_view).collect(),
                raw_images: imgs.iter().map(|i| i.raw_image).collect(),
                present_semaphores: imgs.iter().map(|i| i.present_semaphore).collect(),
                acquire_semaphores: core::mem::take(&mut s.acquire_semaphores),
            };
            s.raw_swapchain = 0;
            (ret, imgs)
        };
        retire_swapchain_image_handles(&mut state, &drained_imgs);
        let _ = state
            .swapchains
            .retire(id.index, id.generation, id.device_id)?;
        let _ = state.swapchains.drain_completed(SubmissionTicket(u64::MAX));
        state.retired_swapchains.push(ret);
        Ok(())
    }
}
