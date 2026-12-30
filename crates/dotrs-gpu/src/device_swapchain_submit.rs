use dotrs_gpu_pal::{PalAcquireStatus, PalPresentStatus};

use crate::command::CommandEncoder;
use crate::device::{Device, DeviceBackend, DeviceState};
use crate::device_submit::{mark_image_core_used, mark_view_parent_used, translate_command_buffer};
use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::{SubmissionTicket, SwapchainId};
use crate::surface::{AcquireOutcome, MockSwapchainStatus, PresentOutcome, SwapchainFrame};
use crate::texture::TextureLayout;

impl Device {
    /// Swapchain から次フレーム画像を取得します（`frame_slot` の前回チケット完了を自動待機）。
    pub fn try_acquire_next_frame(
        &self,
        id: SwapchainId,
        timeout_ns: u64,
    ) -> GpuResult<AcquireOutcome> {
        let wait_ticket = {
            let state = self.state.lock();
            let s = state
                .swapchains
                .get(id.index, id.generation, id.device_id)?;
            if s.minimized {
                return Ok(AcquireOutcome::Minimized);
            }
            if s.active_acquired.is_some() {
                return Err(GpuError::new(
                    GpuErrorKind::SwapchainFrameAlreadyAcquired,
                    "すでに未提出の Swapchain フレームが Acquire 済みです",
                ));
            }
            s.in_flight_tickets
                .get(s.frame_slot as usize)
                .copied()
                .unwrap_or(SubmissionTicket(0))
        };
        if wait_ticket.0 > 0 {
            let _ = self.try_wait(wait_ticket, timeout_ns)?;
        }

        let mut state = self.state.lock();
        let (raw_swp, frame_slot, acquire_sem, epoch, width, height, format, mock_inj) = {
            let s = state
                .swapchains
                .get_mut(id.index, id.generation, id.device_id)?;
            if s.minimized {
                return Ok(AcquireOutcome::Minimized);
            }
            if s.active_acquired.is_some() {
                return Err(GpuError::new(
                    GpuErrorKind::SwapchainFrameAlreadyAcquired,
                    "すでに未提出の Swapchain フレームが Acquire 済みです",
                ));
            }
            let sem = s
                .acquire_semaphores
                .get(s.frame_slot as usize)
                .copied()
                .unwrap_or(0);
            let inj = match s.mock_injected {
                Some(MockSwapchainStatus::AcquireOutOfDate)
                | Some(MockSwapchainStatus::AcquireSuboptimal) => s.mock_injected.take(),
                _ => None,
            };
            (
                s.raw_swapchain,
                s.frame_slot,
                sem,
                s.epoch,
                s.width,
                s.height,
                s.format,
                inj,
            )
        };

        let acq = match &mut state.backend {
            DeviceBackend::Vulkan(pal) => {
                pal.acquire_next_image(raw_swp, timeout_ns, acquire_sem)?
            }
            DeviceBackend::BareMetal(drv) => drv.acquire_next_image(raw_swp, timeout_ns)?,
            DeviceBackend::Mock(_) => match mock_inj {
                Some(MockSwapchainStatus::AcquireOutOfDate) => PalAcquireStatus::OutOfDate,
                Some(MockSwapchainStatus::AcquireSuboptimal) => {
                    let s = state
                        .swapchains
                        .get(id.index, id.generation, id.device_id)?;
                    let cnt = s.images.len().max(1);
                    PalAcquireStatus::Acquired {
                        image_index: (s.mock_present_count as usize % cnt) as u32,
                        suboptimal: true,
                    }
                }
                _ => {
                    let s = state
                        .swapchains
                        .get(id.index, id.generation, id.device_id)?;
                    let cnt = s.images.len().max(1);
                    PalAcquireStatus::Acquired {
                        image_index: (s.mock_present_count as usize % cnt) as u32,
                        suboptimal: false,
                    }
                }
            },
        };

        match acq {
            PalAcquireStatus::Timeout => Ok(AcquireOutcome::Timeout),
            PalAcquireStatus::OutOfDate => Ok(AcquireOutcome::OutOfDate),
            PalAcquireStatus::Acquired {
                image_index,
                suboptimal,
            } => {
                let (tex_id, view_id) = {
                    let s = state
                        .swapchains
                        .get_mut(id.index, id.generation, id.device_id)?;
                    let img = s.images.get(image_index as usize).ok_or_else(|| {
                        GpuError::new(
                            GpuErrorKind::OutOfBounds,
                            "Acquire された image_index が範囲外です",
                        )
                    })?;
                    s.active_acquired = Some(crate::device_swapchain::ActiveAcquiredFrame {
                        image_index,
                        frame_slot,
                        epoch,
                    });
                    (img.texture, img.view)
                };
                if let Ok(tex) =
                    state
                        .textures
                        .get_mut(tex_id.index, tex_id.generation, tex_id.device_id)
                {
                    for slot in &mut tex.subresource_layouts {
                        *slot = TextureLayout::Undefined;
                    }
                }
                Ok(AcquireOutcome::Acquired(SwapchainFrame {
                    swapchain: id,
                    texture: tex_id,
                    view: view_id,
                    image_index,
                    width,
                    height,
                    format,
                    suboptimal,
                    epoch,
                    frame_slot,
                }))
            }
        }
    }

    /// 2 階層 Binary＋Timeline セマフォ同期でコマンド提出と Present を一括実行します。
    pub fn try_submit_and_present(
        &self,
        encoder: CommandEncoder,
        frame: &SwapchainFrame,
    ) -> GpuResult<(SubmissionTicket, PresentOutcome)> {
        let cmd_buf = encoder.try_finish()?;
        let mut state = self.state.lock();
        let (
            raw_swp,
            acquire_sem,
            present_sem,
            frame_slot,
            frame_count,
            expected_tex,
            expected_raw_img,
            mock_inj,
        ) = {
            let s = state.swapchains.get(
                frame.swapchain.index,
                frame.swapchain.generation,
                frame.swapchain.device_id,
            )?;
            let Some(active) = s.active_acquired.as_ref() else {
                return Err(GpuError::new(
                    GpuErrorKind::InvalidSwapchainFrame,
                    "アクティブな Acquire 済みフレームが存在しません",
                ));
            };
            if active.epoch != frame.epoch
                || active.image_index != frame.image_index
                || active.frame_slot != frame.frame_slot
            {
                return Err(GpuError::new(
                    GpuErrorKind::InvalidSwapchainFrame,
                    "渡された SwapchainFrame が現在アクティブなフレームと一致しません",
                ));
            }
            let img = s.images.get(frame.image_index as usize).ok_or_else(|| {
                GpuError::new(
                    GpuErrorKind::InvalidSwapchainFrame,
                    "SwapchainFrame の image_index が不正です",
                )
            })?;
            let acq_sem = s
                .acquire_semaphores
                .get(active.frame_slot as usize)
                .copied()
                .unwrap_or(0);
            let inj = match s.mock_injected {
                Some(MockSwapchainStatus::PresentOutOfDate)
                | Some(MockSwapchainStatus::PresentSuboptimal) => s.mock_injected,
                _ => None,
            };
            (
                s.raw_swapchain,
                acq_sem,
                img.present_semaphore,
                active.frame_slot,
                s.frames_in_flight.max(1),
                img.texture,
                img.raw_image,
                inj,
            )
        };
        if frame.texture != expected_tex {
            return Err(GpuError::new(
                GpuErrorKind::InvalidSwapchainFrame,
                "SwapchainFrame の TextureId が一致しません",
            ));
        }

        let (pal_cmds, extra_views) =
            translate_command_buffer(&mut state, &cmd_buf, self.capabilities.draw_indirect_count)?;

        // Vulkan 投入前に必ず PresentSrc レイアウト遷移済みを Safe Rust で検証する。
        let final_layout = state
            .textures
            .get(
                frame.texture.index,
                frame.texture.generation,
                frame.texture.device_id,
            )?
            .subresource_layouts
            .first()
            .copied()
            .unwrap_or(TextureLayout::Undefined);
        if final_layout != TextureLayout::PresentSrc {
            if let Ok(t) = state.textures.get_mut(
                frame.texture.index,
                frame.texture.generation,
                frame.texture.device_id,
            ) {
                for slot in &mut t.subresource_layouts {
                    *slot = TextureLayout::Undefined;
                }
            }
            return Err(GpuError::new(
                GpuErrorKind::InvalidTextureLayout,
                "try_submit_and_present 前に Swapchain 画像を TextureLayout::PresentSrc へ遷移してください",
            ));
        }

        let mut mock_first_px = [0u8; 4];
        let (ticket, pstatus) = match &mut state.backend {
            DeviceBackend::Vulkan(pal) => {
                let (tk, ps) = pal.submit_and_present(
                    &pal_cmds,
                    acquire_sem,
                    present_sem,
                    raw_swp,
                    frame.image_index,
                )?;
                (SubmissionTicket(tk), ps)
            }
            DeviceBackend::BareMetal(drv) => {
                let tk = drv.submit_compute(0, &[], &[], [1, 1, 1])?;
                let ps = drv.present_image(raw_swp, frame.image_index)?;
                (SubmissionTicket(tk), ps)
            }
            DeviceBackend::Mock(mock) => {
                let tk = mock.submit(&pal_cmds)?;
                if let Some((_, mimg)) = mock.images.iter().find(|(k, _)| *k == expected_raw_img)
                    && let Some(slice) = mimg.data.get(0..4)
                    && let Ok(arr) = <[u8; 4]>::try_from(slice)
                {
                    mock_first_px = arr;
                }
                let ps = match mock_inj {
                    Some(MockSwapchainStatus::PresentOutOfDate) => PalPresentStatus::OutOfDate,
                    Some(MockSwapchainStatus::PresentSuboptimal) => PalPresentStatus::Suboptimal,
                    _ => PalPresentStatus::Presented,
                };
                (tk, ps)
            }
        };
        if matches!(state.backend, DeviceBackend::Mock(_))
            && let Ok(s) = state.swapchains.get_mut(
                frame.swapchain.index,
                frame.swapchain.generation,
                frame.swapchain.device_id,
            )
        {
            s.mock_present_count = s.mock_present_count.saturating_add(1);
            s.mock_last_pixel = mock_first_px;
            if mock_inj.is_some() {
                s.mock_injected = None;
            }
        }

        state.last_ticket = ticket.0;
        if let Ok(s) = state.swapchains.get_mut(
            frame.swapchain.index,
            frame.swapchain.generation,
            frame.swapchain.device_id,
        ) {
            s.active_acquired = None;
            if let Some(slot_t) = s.in_flight_tickets.get_mut(frame_slot as usize) {
                *slot_t = ticket;
            }
            s.frame_slot = frame_slot.saturating_add(1) % frame_count;
        }
        mark_command_refs_used(&mut state, &cmd_buf, &extra_views, ticket);

        let outcome = match pstatus {
            PalPresentStatus::Presented => PresentOutcome::Presented,
            PalPresentStatus::Suboptimal => PresentOutcome::Suboptimal,
            PalPresentStatus::OutOfDate => PresentOutcome::OutOfDate,
        };
        Ok((ticket, outcome))
    }

    /// `MockBackend` Swapchain に次回の擬似 `OutOfDate` / `Suboptimal` 状態を注入します。
    pub fn try_mock_inject_swapchain_status(
        &self,
        id: SwapchainId,
        status: MockSwapchainStatus,
    ) -> GpuResult<()> {
        let mut state = self.state.lock();
        if !matches!(state.backend, DeviceBackend::Mock(_)) {
            return Err(GpuError::new(
                GpuErrorKind::UnsupportedPlatform,
                "Mock 状態注入は MockBackend 専用です",
            ));
        }
        let s = state
            .swapchains
            .get_mut(id.index, id.generation, id.device_id)?;
        s.mock_injected = Some(status);
        Ok(())
    }

    /// `MockBackend` Swapchain の累計 Present 回数と直近先頭ピクセルを返します。
    pub fn try_mock_swapchain_present_info(&self, id: SwapchainId) -> GpuResult<(u64, [u8; 4])> {
        let state = self.state.lock();
        if !matches!(state.backend, DeviceBackend::Mock(_)) {
            return Err(GpuError::new(
                GpuErrorKind::UnsupportedPlatform,
                "Mock Present 情報取得は MockBackend 専用です",
            ));
        }
        let s = state
            .swapchains
            .get(id.index, id.generation, id.device_id)?;
        Ok((s.mock_present_count, s.mock_last_pixel))
    }
}

fn mark_command_refs_used(
    state: &mut DeviceState,
    cmd_buf: &crate::command::CommandBuffer,
    extra_views: &[crate::handle::TextureViewId],
    ticket: SubmissionTicket,
) {
    for b in &cmd_buf.referenced_buffers {
        let _ = state
            .buffers
            .mark_used(b.index, b.generation, b.device_id, ticket);
    }
    for bg in &cmd_buf.referenced_bind_groups {
        let _ = state
            .bind_groups
            .mark_used(bg.index, bg.generation, bg.device_id, ticket);
        let vids = state
            .bind_groups
            .get(bg.index, bg.generation, bg.device_id)
            .map(|r| r.referenced_views.clone())
            .unwrap_or_default();
        for vid in vids {
            let _ = state
                .texture_views
                .mark_used(vid.index, vid.generation, vid.device_id, ticket);
            mark_view_parent_used(state, vid, ticket);
        }
    }
    for l in &cmd_buf.referenced_layouts {
        let _ = state
            .layouts
            .mark_used(l.index, l.generation, l.device_id, ticket);
    }
    for p in &cmd_buf.referenced_pipelines {
        let _ = state
            .pipelines
            .mark_used(p.index, p.generation, p.device_id, ticket);
    }
    for rp in &cmd_buf.referenced_render_pipelines {
        let _ = state
            .render_pipelines
            .mark_used(rp.index, rp.generation, rp.device_id, ticket);
    }
    for t in &cmd_buf.referenced_textures {
        let _ = state
            .textures
            .mark_used(t.index, t.generation, t.device_id, ticket);
        mark_image_core_used(state, *t, ticket);
    }
    for v in cmd_buf
        .referenced_texture_views
        .iter()
        .chain(extra_views.iter())
    {
        let _ = state
            .texture_views
            .mark_used(v.index, v.generation, v.device_id, ticket);
        mark_view_parent_used(state, *v, ticket);
    }
    for q in &cmd_buf.referenced_queries {
        let _ = state
            .queries
            .mark_used(q.index, q.generation, q.device_id, ticket);
    }
}
