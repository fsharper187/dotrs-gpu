use alloc::vec;
use alloc::vec::Vec;

use dotrs_gpu_pal::{PalImageAspect, PalImageViewDesc, PalImageViewDimension, PalSwapchainDesc};

use crate::device::{DeviceBackend, DeviceState, ImageCore, TextureRes, TextureViewRes};
use crate::device_swapchain::SwapchainImageEntry;
use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::{SubmissionTicket, TextureId, TextureViewId};
use crate::render_types::TextureFormat;
use crate::surface::{
    CompositeAlpha, CompositeAlphaFlags, PresentMode, SurfaceCapabilities, SurfaceFormatPreference,
    pal_format_to_texture,
};
use crate::texture::{TextureDescriptor, TextureLayout, TextureUsage};

pub(crate) fn mock_surface_capabilities(width: u32, height: u32) -> SurfaceCapabilities {
    let cur = if width == 0 || height == 0 {
        Some((0, 0))
    } else {
        Some((width, height))
    };
    SurfaceCapabilities {
        formats: vec![
            TextureFormat::Bgra8Unorm,
            TextureFormat::Rgba8Unorm,
            TextureFormat::Bgra8UnormSrgb,
            TextureFormat::Rgba8UnormSrgb,
        ],
        present_modes: vec![
            PresentMode::Fifo,
            PresentMode::Mailbox,
            PresentMode::Immediate,
        ],
        min_image_count: 2,
        max_image_count: Some(8),
        current_extent: cur,
        min_extent: (1, 1),
        max_extent: (16_384, 16_384),
        supported_usage: TextureUsage::RENDER_ATTACHMENT
            .union(TextureUsage::COPY_SRC)
            .union(TextureUsage::COPY_DST),
        supported_composite_alpha: CompositeAlphaFlags(
            CompositeAlphaFlags::OPAQUE.0 | CompositeAlphaFlags::INHERIT.0,
        ),
    }
}

fn pick_surface_format(
    avail: &[(TextureFormat, i32)],
    pref: SurfaceFormatPreference,
) -> GpuResult<(TextureFormat, i32)> {
    if avail.is_empty() {
        return Err(GpuError::new(
            GpuErrorKind::SurfaceNotSupported,
            "サーフェスが対応するカラーフォーマットが見つかりません",
        ));
    }
    let search = |target: TextureFormat| avail.iter().copied().find(|&(f, _)| f == target);
    let chosen = match pref {
        SurfaceFormatPreference::SrgbPreferred => search(TextureFormat::Bgra8UnormSrgb)
            .or_else(|| search(TextureFormat::Rgba8UnormSrgb))
            .or_else(|| avail.first().copied()),
        SurfaceFormatPreference::LinearPreferred => search(TextureFormat::Bgra8Unorm)
            .or_else(|| search(TextureFormat::Rgba8Unorm))
            .or_else(|| avail.first().copied()),
        SurfaceFormatPreference::Exact(fmt) => search(fmt),
    };
    chosen.ok_or_else(|| {
        GpuError::new(
            GpuErrorKind::FeatureNotSupported,
            "要求された Swapchain フォーマットは非対応です",
        )
    })
}

fn pick_present_mode(avail: &[PresentMode], desired: PresentMode) -> PresentMode {
    if avail.contains(&desired) {
        desired
    } else if avail.contains(&PresentMode::Fifo) {
        PresentMode::Fifo
    } else {
        avail.first().copied().unwrap_or(PresentMode::Fifo)
    }
}

fn pick_composite_alpha(flags: CompositeAlphaFlags, desired: CompositeAlpha) -> u32 {
    if flags.contains(desired) {
        return desired.bit();
    }
    for cand in [
        CompositeAlpha::Opaque,
        CompositeAlpha::PreMultiplied,
        CompositeAlpha::PostMultiplied,
        CompositeAlpha::Inherit,
    ] {
        if flags.contains(cand) {
            return cand.bit();
        }
    }
    CompositeAlpha::Opaque.bit()
}

fn resolve_extent(caps: &SurfaceCapabilities, req_w: u32, req_h: u32) -> Option<(u32, u32)> {
    if req_w == 0 || req_h == 0 {
        return None;
    }
    if let Some((cw, ch)) = caps.current_extent {
        if cw == 0 || ch == 0 {
            return None;
        }
        return Some((cw, ch));
    }
    let w = req_w.clamp(caps.min_extent.0, caps.max_extent.0.max(caps.min_extent.0));
    let h = req_h.clamp(caps.min_extent.1, caps.max_extent.1.max(caps.min_extent.1));
    if w == 0 || h == 0 { None } else { Some((w, h)) }
}

pub(crate) struct BuiltSwapchain {
    pub(crate) raw_swapchain: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: TextureFormat,
    pub(crate) color_space: i32,
    pub(crate) images: Vec<SwapchainImageEntry>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_swapchain_resources(
    state: &mut DeviceState,
    device_id: u16,
    raw_surface: u64,
    surface_uid: u64,
    req_w: u32,
    req_h: u32,
    format_preference: SurfaceFormatPreference,
    desired_present_mode: PresentMode,
    desired_image_count: u32,
    extra_usage: TextureUsage,
    desired_alpha: CompositeAlpha,
    old_swapchain: u64,
) -> GpuResult<Option<BuiltSwapchain>> {
    let (caps, avail_fmts, pre_transform) = match &state.backend {
        DeviceBackend::Vulkan(pal) => {
            let p = pal.surface_capabilities(raw_surface)?;
            let fmts: Vec<(TextureFormat, i32)> = p
                .formats
                .iter()
                .filter_map(|sf| pal_format_to_texture(sf.format).map(|tf| (tf, sf.color_space)))
                .collect();
            (SurfaceCapabilities::from_pal(&p), fmts, p.current_transform)
        }
        DeviceBackend::BareMetal(drv) => {
            let p = drv.surface_capabilities(raw_surface)?;
            let fmts: Vec<(TextureFormat, i32)> = p
                .formats
                .iter()
                .filter_map(|sf| pal_format_to_texture(sf.format).map(|tf| (tf, sf.color_space)))
                .collect();
            (SurfaceCapabilities::from_pal(&p), fmts, p.current_transform)
        }
        DeviceBackend::Mock(_) => {
            let c = mock_surface_capabilities(req_w, req_h);
            let fmts: Vec<(TextureFormat, i32)> = c.formats.iter().map(|&f| (f, 0)).collect();
            (c, fmts, 1)
        }
    };
    let Some((width, height)) = resolve_extent(&caps, req_w, req_h) else {
        return Ok(None);
    };
    let (format, color_space) = pick_surface_format(&avail_fmts, format_preference)?;
    let present_mode = pick_present_mode(&caps.present_modes, desired_present_mode);
    let min_img = caps.min_image_count.max(1);
    let max_img = caps.max_image_count.unwrap_or(u32::MAX);
    let image_count = desired_image_count.clamp(min_img, max_img.max(min_img));
    let eff_usage =
        TextureUsage::RENDER_ATTACHMENT.union(TextureUsage(extra_usage.0 & caps.supported_usage.0));
    let alpha = pick_composite_alpha(caps.supported_composite_alpha, desired_alpha);

    let pal_desc = PalSwapchainDesc {
        surface: raw_surface,
        min_image_count: image_count,
        format: format.to_pal(),
        color_space,
        width,
        height,
        usage: eff_usage.to_pal(format),
        pre_transform,
        composite_alpha: alpha,
        present_mode: present_mode.to_pal(),
        old_swapchain,
    };

    let (raw_swapchain, raw_images) = match &mut state.backend {
        DeviceBackend::Vulkan(pal) => pal.create_swapchain(&pal_desc)?,
        DeviceBackend::BareMetal(drv) => drv.create_swapchain(&pal_desc)?,
        DeviceBackend::Mock(mock) => {
            let swp_id = mock.alloc_id();
            let mut imgs = Vec::with_capacity(image_count as usize);
            let tex_desc = TextureDescriptor::new_2d(width, height, format, eff_usage);
            for _ in 0..image_count {
                imgs.push(mock.create_image(tex_desc)?);
            }
            (swp_id, imgs)
        }
    };
    {
        let mut reg = state.surfaces.lock();
        if let Err(e) = reg.add_swapchain_ref(surface_uid) {
            if let DeviceBackend::Vulkan(pal) = &state.backend {
                pal.destroy_swapchain(raw_swapchain);
            }
            return Err(e);
        }
    }

    let tex_desc = TextureDescriptor::new_2d(width, height, format, eff_usage);
    let mut entries: Vec<SwapchainImageEntry> = Vec::with_capacity(raw_images.len());
    for raw_img in raw_images {
        let view_desc = PalImageViewDesc {
            image: raw_img,
            format: format.to_pal(),
            dimension: PalImageViewDimension::D2,
            aspect: PalImageAspect(PalImageAspect::COLOR),
            base_mip_level: 0,
            mip_level_count: 1,
            base_array_layer: 0,
            array_layer_count: 1,
        };
        let (raw_view, present_sem) = match &mut state.backend {
            DeviceBackend::Vulkan(pal) => {
                let v = pal.create_image_view(&view_desc)?;
                let s = match pal.create_binary_semaphore() {
                    Ok(sem) => sem,
                    Err(e) => {
                        pal.destroy_image_view(v);
                        return Err(GpuError::from(e));
                    }
                };
                (v, s)
            }
            DeviceBackend::BareMetal(drv) => (drv.create_image_view(&view_desc)?, 0),
            DeviceBackend::Mock(mock) => (mock.create_image_view(raw_img, format, 0, 0), 0),
        };
        let uid = state.next_image_uid;
        state.next_image_uid = state.next_image_uid.saturating_add(1);
        state.image_cores.push(ImageCore {
            uid,
            raw_image: raw_img,
            alloc: None,
            active_views: 1,
            texture_retired: false,
            last_ticket: SubmissionTicket(0),
            swapchain_owned: true,
        });
        let (t_idx, t_gen) = state.textures.insert(TextureRes {
            uid,
            desc: tex_desc,
            subresource_layouts: vec![TextureLayout::Undefined],
            swapchain_owned: true,
        })?;
        let tex_id = TextureId::from_parts(t_idx, t_gen, device_id);
        let (v_idx, v_gen) = state.texture_views.insert(TextureViewRes {
            raw_view,
            parent_uid: uid,
            parent_tex: tex_id,
            resolved_format: format,
            base_mip: 0,
            base_layer: 0,
            mip_width: width,
            mip_height: height,
            swapchain_owned: true,
        })?;
        let view_id = TextureViewId::from_parts(v_idx, v_gen, device_id);
        entries.push(SwapchainImageEntry {
            texture: tex_id,
            view: view_id,
            image_uid: uid,
            raw_view,
            raw_image: raw_img,
            present_semaphore: present_sem,
        });
    }

    Ok(Some(BuiltSwapchain {
        raw_swapchain,
        width,
        height,
        format,
        color_space,
        images: entries,
    }))
}

pub(crate) fn retire_swapchain_image_handles(
    state: &mut DeviceState,
    images: &[SwapchainImageEntry],
) {
    for img in images {
        let _ = state
            .texture_views
            .retire(img.view.index, img.view.generation, img.view.device_id);
        let _ = state.textures.retire(
            img.texture.index,
            img.texture.generation,
            img.texture.device_id,
        );
        if let Some(pos) = state
            .image_cores
            .iter()
            .position(|c| c.uid == img.image_uid)
        {
            let _ = state.image_cores.swap_remove(pos);
        }
    }
}
