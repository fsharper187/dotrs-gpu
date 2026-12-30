use alloc::format;
use alloc::string::String;
use dotrs_gpu::{
    AcquireOutcome, BackendPreference, ColorAttachment, CommandEncoder, DeviceDescriptor,
    GpuErrorKind, HiddenTestSurfaceTarget, Instance, InstanceDescriptor, MockSwapchainStatus,
    PresentOutcome, ReconfigureOutcome, RenderArea, RenderPassDescriptor, SurfaceDescriptor,
    SurfaceHandle, SwapchainDescriptor, TextureBarrier, TextureLayout,
};

/// 実証テスト ③: 境界異常系・親子破棄順序保護・`MockBackend` Swapchain 状態機械網羅
pub fn run_swapchain_safety_and_mock() -> Result<String, String> {
    let mock_inst = Instance::try_create(
        &InstanceDescriptor::new("mock-wsi").with_backend(BackendPreference::Mock),
    )
    .map_err(|e| format!("mock inst: {e}"))?;

    // 1. ゼロ値ハンドル 6 パターンを InvalidSurfaceHandle で拒絶
    let bad_handles = [
        SurfaceHandle::Win32 {
            hinstance: 0,
            hwnd: 1,
        },
        SurfaceHandle::Win32 {
            hinstance: 1,
            hwnd: 0,
        },
        SurfaceHandle::Xcb {
            connection: 0,
            window: 1,
        },
        SurfaceHandle::Xcb {
            connection: 1,
            window: 0,
        },
        SurfaceHandle::Wayland {
            display: 0,
            surface: 1,
        },
        SurfaceHandle::Wayland {
            display: 1,
            surface: 0,
        },
    ];
    for bh in bad_handles {
        if !matches!(
            mock_inst.try_create_surface(&SurfaceDescriptor::new(bh)),
            Err(e) if e.kind() == GpuErrorKind::InvalidSurfaceHandle
        ) {
            return Err(format!("ゼロ値ハンドルが拒絶されませんでした: {bh:?}"));
        }
    }

    let surf = mock_inst
        .try_create_surface(&SurfaceDescriptor::new(SurfaceHandle::Headless))
        .map_err(|e| format!("mock surf: {e}"))?;
    let dev = mock_inst
        .try_create_device(&DeviceDescriptor::new().with_compatible_surface(surf))
        .map_err(|e| format!("mock dev: {e}"))?;
    let sc = dev
        .try_create_swapchain(&SwapchainDescriptor::new(surf, 64, 64))
        .map_err(|e| format!("mock sc: {e}"))?;

    let frame = match dev
        .try_acquire_next_frame(sc, 0)
        .map_err(|e| format!("mock acq: {e}"))?
    {
        AcquireOutcome::Acquired(f) => f,
        other => return Err(format!("mock acq 期待外: {other:?}")),
    };

    // 2. Swapchain 所有 Texture/View 直接破棄拒否
    if !matches!(
        dev.try_destroy_texture(frame.texture),
        Err(e) if e.kind() == GpuErrorKind::SwapchainOwnedResource
    ) {
        return Err(String::from(
            "Swapchain 所有 Texture の直接破棄が拒絶されませんでした",
        ));
    }
    if !matches!(
        dev.try_destroy_texture_view(frame.view),
        Err(e) if e.kind() == GpuErrorKind::SwapchainOwnedResource
    ) {
        return Err(String::from(
            "Swapchain 所有 TextureView の直接破棄が拒絶されませんでした",
        ));
    }

    // 3. 二重 Acquire 拒絶
    if !matches!(
        dev.try_acquire_next_frame(sc, 0),
        Err(e) if e.kind() == GpuErrorKind::SwapchainFrameAlreadyAcquired
    ) {
        return Err(String::from("二重 Acquire が拒絶されませんでした"));
    }

    // 4. PresentSrc バリア忘れの Safe Rust 遮断（提出前 InvalidTextureLayout）
    let mut bad_enc = CommandEncoder::new();
    bad_enc
        .try_texture_barrier(&[TextureBarrier::new(
            frame.texture,
            TextureLayout::Undefined,
            TextureLayout::ColorAttachment,
        )])
        .map_err(|e| format!("bad bar: {e}"))?;
    bad_enc
        .try_begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[ColorAttachment::clear(frame.view, [0.0, 0.0, 1.0, 1.0])],
            depth_stencil_attachment: None,
            render_area: RenderArea::new(64, 64),
        })
        .map_err(|e| format!("bad pass: {e}"))?;
    bad_enc
        .try_end_render_pass()
        .map_err(|e| format!("bad end: {e}"))?;
    if !matches!(
        dev.try_submit_and_present(bad_enc, &frame),
        Err(e) if e.kind() == GpuErrorKind::InvalidTextureLayout
    ) {
        return Err(String::from(
            "PresentSrc 未遷移提出が InvalidTextureLayout で遮断されませんでした",
        ));
    }

    // 5. 正しい PresentSrc 遷移で提出成功 & Mock 先頭ピクセル検証
    let mut ok_enc = CommandEncoder::new();
    ok_enc
        .try_texture_barrier(&[TextureBarrier::new(
            frame.texture,
            TextureLayout::Undefined,
            TextureLayout::ColorAttachment,
        )])
        .map_err(|e| format!("ok bar1: {e}"))?;
    ok_enc
        .try_begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[ColorAttachment::clear(frame.view, [1.0, 0.0, 0.0, 1.0])],
            depth_stencil_attachment: None,
            render_area: RenderArea::new(64, 64),
        })
        .map_err(|e| format!("ok pass: {e}"))?;
    ok_enc
        .try_end_render_pass()
        .map_err(|e| format!("ok end: {e}"))?;
    ok_enc
        .try_texture_barrier(&[TextureBarrier::new(
            frame.texture,
            TextureLayout::ColorAttachment,
            TextureLayout::PresentSrc,
        )])
        .map_err(|e| format!("ok bar2: {e}"))?;
    let (_, pout) = dev
        .try_submit_and_present(ok_enc, &frame)
        .map_err(|e| format!("ok present: {e}"))?;
    if pout != PresentOutcome::Presented {
        return Err(format!("期待外 PresentOutcome: {pout:?}"));
    }
    let (pcnt, px) = dev
        .try_mock_swapchain_present_info(sc)
        .map_err(|e| format!("mock info: {e}"))?;
    if pcnt != 1 || px != [0, 0, 255, 255] {
        return Err(format!("Mock Present 情報不一致: count={pcnt} px={px:?}"));
    }

    // 6. Suboptimal / OutOfDate 注入リカバリ検証
    dev.try_mock_inject_swapchain_status(sc, MockSwapchainStatus::AcquireSuboptimal)
        .map_err(|e| format!("inj sub: {e}"))?;
    let f_sub = match dev
        .try_acquire_next_frame(sc, 0)
        .map_err(|e| format!("acq sub: {e}"))?
    {
        AcquireOutcome::Acquired(f) if f.suboptimal => f,
        other => return Err(format!("Suboptimal 注入不一致: {other:?}")),
    };
    dev.try_mock_inject_swapchain_status(sc, MockSwapchainStatus::PresentOutOfDate)
        .map_err(|e| format!("inj ood: {e}"))?;
    let mut r_enc = CommandEncoder::new();
    r_enc
        .try_texture_barrier(&[TextureBarrier::new(
            f_sub.texture,
            TextureLayout::Undefined,
            TextureLayout::PresentSrc,
        )])
        .map_err(|e| format!("r bar: {e}"))?;
    if !matches!(
        dev.try_submit_and_present(r_enc, &f_sub),
        Ok((_, PresentOutcome::OutOfDate))
    ) {
        return Err(String::from("Present OutOfDate 注入不一致"));
    }
    if !matches!(
        dev.try_reconfigure_swapchain(sc, 96, 48),
        Ok(ReconfigureOutcome::Ready {
            width: 96,
            height: 48,
            ..
        })
    ) {
        return Err(String::from("OutOfDate 後の Reconfigure 失敗"));
    }

    // 7. 親 Surface を子 Swapchain より先に破棄要求した場合の順序保護（Mock）
    mock_inst
        .try_destroy_surface(surf)
        .map_err(|e| format!("mock destroy parent first: {e}"))?;
    if mock_inst.pending_retired_surface_count() != 1 {
        return Err(String::from(
            "子 Swapchain 生存中に親 Surface が遅延破棄待機されませんでした",
        ));
    }
    dev.try_destroy_swapchain(sc)
        .map_err(|e| format!("mock destroy child: {e}"))?;
    let _ = dev
        .try_collect_garbage()
        .map_err(|e| format!("mock gc: {e}"))?;
    if mock_inst.pending_retired_surface_count() != 0 {
        return Err(String::from(
            "子 Swapchain 回収後も親 Surface が解放されませんでした",
        ));
    }

    // 8. 実 Vulkan WSI でも親 Surface 先行破棄 -> 子 Swapchain 後破棄の順序保護を確認
    let vk_inst = Instance::try_create(
        &InstanceDescriptor::new("vk-parent-first").with_backend(BackendPreference::Vulkan),
    )
    .map_err(|e| format!("vk inst: {e}"))?;
    let probe = HiddenTestSurfaceTarget::try_create(32, 32).ok();
    let vk_surf = if let Some(ref p) = probe {
        vk_inst.try_create_surface(&SurfaceDescriptor::new(p.surface_handle()))
    } else {
        vk_inst.try_create_surface(&SurfaceDescriptor::new(SurfaceHandle::Headless))
    }
    .map_err(|e| format!("vk surf: {e}"))?;
    let vk_dev = vk_inst
        .try_create_device(&DeviceDescriptor::new().with_compatible_surface(vk_surf))
        .map_err(|e| format!("vk dev: {e}"))?;
    let vk_sc = vk_dev
        .try_create_swapchain(&SwapchainDescriptor::new(vk_surf, 32, 32))
        .map_err(|e| format!("vk sc: {e}"))?;
    vk_inst
        .try_destroy_surface(vk_surf)
        .map_err(|e| format!("vk destroy surface first: {e}"))?;
    if vk_inst.pending_retired_surface_count() != 1 {
        return Err(String::from(
            "実 Vulkan で親 Surface が遅延破棄保護されませんでした",
        ));
    }
    vk_dev
        .try_destroy_swapchain(vk_sc)
        .map_err(|e| format!("vk destroy swp: {e}"))?;
    let _ = vk_dev
        .try_wait_idle()
        .map_err(|e| format!("vk wait_idle: {e}"))?;
    if vk_inst.pending_retired_surface_count() != 0 {
        return Err(String::from(
            "実 Vulkan で子 Swapchain 回収後に親 Surface が解放されませんでした",
        ));
    }
    drop(vk_dev);
    drop(vk_inst);
    drop(probe);

    Ok(String::from(
        "ゼロ値6種, 所有破棄拒否, 二重Acq, PresentSrc遮断, OutOfDate復旧, 親子破棄順序(Mock+Vulkan)OK",
    ))
}
