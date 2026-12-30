use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use dotrs_gpu::error::GpuResult;
use dotrs_gpu::spirv::{BuiltIn, Decoration, ExecutionModel, SpirvBuilder, StorageClass};
use dotrs_gpu::{
    AcquireOutcome, BackendPreference, BufferDescriptor, BufferTextureCopyRegion, BufferUsage,
    ColorAttachment, ColorTargetState, CommandEncoder, CompareFunction, DepthStencilAttachment,
    DepthStencilState, Device, DeviceDescriptor, FragmentState, GpuErrorKind,
    HiddenTestSurfaceTarget, Instance, InstanceDescriptor, MemoryLocation, PresentMode,
    PresentOutcome, PrimitiveState, ReconfigureOutcome, RenderArea, RenderPassDescriptor,
    RenderPipelineDescriptor, SurfaceDescriptor, SurfaceFormatPreference, SurfaceHandle,
    SwapchainDescriptor, TextureBarrier, TextureDescriptor, TextureFormat, TextureLayout,
    TextureUsage, VertexState,
};

struct WsiTestEnv {
    inst: Instance,
    dev: Device,
    surface: dotrs_gpu::SurfaceId,
    probe: Option<HiddenTestSurfaceTarget>,
    kind_label: &'static str,
}

impl WsiTestEnv {
    fn create(width: u32, height: u32) -> Result<Self, String> {
        let inst = Instance::try_create(
            &InstanceDescriptor::new("dotrs-gpu-wsi-suite").with_backend(BackendPreference::Vulkan),
        )
        .map_err(|e| format!("Vulkan インスタンス作成失敗: {e}"))?;

        let (surface, probe, kind_label) = match HiddenTestSurfaceTarget::try_create(width, height)
        {
            Ok(p) => {
                let s = inst
                    .try_create_surface(&SurfaceDescriptor::new(p.surface_handle()))
                    .map_err(|e| format!("Win32 非表示 HWND Surface 作成失敗: {e}"))?;
                (s, Some(p), "VK_KHR_win32_surface")
            }
            Err(_) => {
                let s = inst
                    .try_create_surface(&SurfaceDescriptor::new(SurfaceHandle::Headless))
                    .map_err(|e| format!("VK_EXT_headless_surface 作成失敗: {e}"))?;
                (s, None, "VK_EXT_headless_surface")
            }
        };

        let dev = inst
            .try_create_device(&DeviceDescriptor::new().with_compatible_surface(surface))
            .map_err(|e| format!("Present 互換デバイス作成失敗 ({kind_label}): {e}"))?;
        if !dev.capabilities().swapchain_supported {
            return Err(format!(
                "互換デバイスで swapchain_supported が false です ({kind_label})"
            ));
        }
        Ok(Self {
            inst,
            dev,
            surface,
            probe,
            kind_label,
        })
    }

    fn resize_target(&mut self, w: u32, h: u32) -> Result<(), String> {
        if let Some(p) = self.probe.as_mut() {
            p.try_resize(w, h)
                .map_err(|e| format!("非表示ウィンドウリサイズ失敗: {e}"))?;
        }
        Ok(())
    }

    fn cleanup(self) {
        let _ = self.dev.try_wait_idle();
        let _ = self.dev.try_collect_garbage();
        let _ = self.inst.try_destroy_surface(self.surface);
        drop(self.dev);
        drop(self.inst);
        drop(self.probe);
    }
}

fn build_fullscreen_quad_vs() -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let i32_ty = b.type_i32();
    let v4 = b.type_vec4();
    let p_in_i32 = b.type_pointer(StorageClass::Input, i32_ty);
    let p_out_v4 = b.type_pointer(StorageClass::Output, v4);
    let p_fn_v4 = b.type_pointer(StorageClass::Function, v4);

    let v_idx = b.global_var(p_in_i32, StorageClass::Input);
    b.decorate(v_idx, Decoration::BuiltIn, &[BuiltIn::VertexIndex as u32]);
    let out_pos = b.global_var(p_out_v4, StorageClass::Output);
    b.decorate(out_pos, Decoration::BuiltIn, &[BuiltIn::Position as u32]);

    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let pos_var = b.local_var(p_fn_v4);
    let vi = b.load(i32_ty, v_idx);
    let c0 = b.const_f32(0.0);
    let c1 = b.const_f32(1.0);
    let cm1 = b.const_f32(-1.0);
    let c3 = b.const_f32(3.0);
    let c025 = b.const_f32(0.25);
    let c075 = b.const_f32(0.75);

    // vertices 0..3: 手前 z=0.25 のフルスクリーン三角形 / 3..6: 奥 z=0.75 のフルスクリーン三角形
    let ci0 = b.const_i32(0);
    let ci1 = b.const_i32(1);
    let ci2 = b.const_i32(2);
    let ci3 = b.const_i32(3);
    let ci4 = b.const_i32(4);

    let f_top_left = b.const_composite(v4, &[cm1, cm1, c025, c1]);
    let f_top_right = b.const_composite(v4, &[c3, cm1, c025, c1]);
    let f_bot_left = b.const_composite(v4, &[cm1, c3, c025, c1]);
    let b_top_left = b.const_composite(v4, &[cm1, cm1, c075, c1]);
    let b_top_right = b.const_composite(v4, &[c3, cm1, c075, c1]);
    let b_bot_left = b.const_composite(v4, &[cm1, c3, c075, c1]);

    let eq0 = b.iequal(vi, ci0);
    let eq1 = b.iequal(vi, ci1);
    let eq2 = b.iequal(vi, ci2);
    let eq3 = b.iequal(vi, ci3);
    let eq4 = b.iequal(vi, ci4);
    let _ = c0;

    let mut cur = b_bot_left;
    cur = b.select(v4, eq4, b_top_right, cur);
    cur = b.select(v4, eq3, b_top_left, cur);
    cur = b.select(v4, eq2, f_bot_left, cur);
    cur = b.select(v4, eq1, f_top_right, cur);
    cur = b.select(v4, eq0, f_top_left, cur);
    b.store(pos_var, cur);
    let final_pos = b.load(v4, pos_var);
    b.store(out_pos, final_pos);
    b.ret();
    b.end_function();
    b.set_entry_point_stage(ExecutionModel::Vertex, "main", fid);
    b.finish_vertex()
}

fn build_push_color_fs() -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let v4 = b.type_vec4();
    let pc_struct = b.type_struct(&[v4]);
    b.decorate(pc_struct, Decoration::Block, &[]);
    b.member_decorate(pc_struct, 0, Decoration::Offset, &[0]);

    let p_pc = b.type_pointer(StorageClass::PushConstant, pc_struct);
    let p_pc_v4 = b.type_pointer(StorageClass::PushConstant, v4);
    let p_out_v4 = b.type_pointer(StorageClass::Output, v4);

    let pc_var = b.global_var(p_pc, StorageClass::PushConstant);
    let out_col = b.global_var(p_out_v4, StorageClass::Output);
    b.decorate(out_col, Decoration::Location, &[0]);

    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let i0 = b.const_i32(0);
    let ptr = b.access_chain(p_pc_v4, pc_var, &[i0]);
    let col = b.load(v4, ptr);
    b.store(out_col, col);
    b.ret();
    b.end_function();
    b.set_entry_point_stage(ExecutionModel::Fragment, "main", fid);
    b.finish_fragment()
}

fn normalize_rgba(fmt: TextureFormat, raw: [u8; 4]) -> [u8; 4] {
    let [c0, c1, c2, c3] = raw;
    match fmt {
        TextureFormat::Bgra8Unorm | TextureFormat::Bgra8UnormSrgb => [c2, c1, c0, c3],
        _ => raw,
    }
}

fn read_px_norm(
    buf: &[u8],
    width: usize,
    x: usize,
    y: usize,
    fmt: TextureFormat,
) -> Result<[u8; 4], String> {
    let off = y.saturating_mul(width).saturating_add(x).saturating_mul(4);
    let s = buf
        .get(off..off.saturating_add(4))
        .ok_or_else(|| String::from("Readback ピクセル範囲外"))?;
    let arr = <[u8; 4]>::try_from(s).map_err(|_| String::from("ピクセル変換失敗"))?;
    Ok(normalize_rgba(fmt, arr))
}

fn push_color_bytes(rgba: [f32; 4]) -> [u8; 16] {
    let [r, g, b, a] = rgba;
    let mut out = [0u8; 16];
    let chunks = [
        r.to_le_bytes(),
        g.to_le_bytes(),
        b.to_le_bytes(),
        a.to_le_bytes(),
    ];
    for (ci, ch) in chunks.iter().enumerate() {
        if let Some(dst) = out.get_mut(ci * 4..(ci + 1) * 4) {
            dst.copy_from_slice(ch);
        }
    }
    out
}

/// 実証テスト ①: 実 Vulkan Swapchain 複数フレーム周回（`frames_in_flight=2` × 3 周）＋Early-Z＋Readback＋Present
pub fn run_wsi_swapchain_multiframe() -> Result<String, String> {
    let env = WsiTestEnv::create(64, 64)?;
    let kind = env.kind_label;
    let caps = env
        .dev
        .try_surface_capabilities(env.surface)
        .map_err(|e| format!("surface_capabilities 失敗: {e}"))?;
    let can_copy_src = caps.supported_usage.contains(TextureUsage::COPY_SRC);
    let extra_usage = if can_copy_src {
        TextureUsage::COPY_SRC
    } else {
        TextureUsage(0)
    };
    let sc = env
        .dev
        .try_create_swapchain(
            &SwapchainDescriptor::new(env.surface, 64, 64)
                .with_format_preference(SurfaceFormatPreference::LinearPreferred)
                .with_present_mode(PresentMode::Fifo)
                .with_frames_in_flight(2)
                .with_extra_usage(extra_usage),
        )
        .map_err(|e| format!("Swapchain 作成失敗 ({kind}): {e}"))?;
    let fmt = env
        .dev
        .try_swapchain_format(sc)
        .map_err(|e| format!("format 取得失敗: {e}"))?;
    let (w, h) = env
        .dev
        .try_swapchain_extent(sc)
        .map_err(|e| format!("extent 取得失敗: {e}"))?;

    let (depth_tex, depth_view) = env
        .dev
        .try_create_texture_with_view(&TextureDescriptor::new_2d(
            w,
            h,
            TextureFormat::Depth32Float,
            TextureUsage::RENDER_ATTACHMENT,
        ))
        .map_err(|e| format!("depth 作成失敗: {e}"))?;

    let vs = env
        .dev
        .try_create_shader_module(&build_fullscreen_quad_vs().map_err(|e| format!("VS: {e}"))?)
        .map_err(|e| format!("VS module: {e}"))?;
    let fs = env
        .dev
        .try_create_shader_module(&build_push_color_fs().map_err(|e| format!("FS: {e}"))?)
        .map_err(|e| format!("FS module: {e}"))?;
    let pipe = env
        .dev
        .try_create_render_pipeline(&RenderPipelineDescriptor {
            layouts: &[],
            push_constant_size: 16,
            vertex: VertexState {
                module: vs,
                entry_point: "main",
                buffers: &[],
            },
            fragment: Some(FragmentState {
                module: fs,
                entry_point: "main",
                targets: &[ColorTargetState::replace(fmt)],
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: Some(DepthStencilState::depth(
                TextureFormat::Depth32Float,
                true,
                CompareFunction::Less,
            )),
            cache: None,
        })
        .map_err(|e| format!("pipe: {e}"))?;

    let frame_bytes = (w as u64).saturating_mul(h as u64).saturating_mul(4);
    let rb_bufs = [
        env.dev
            .try_create_buffer(&BufferDescriptor::new(
                frame_bytes,
                BufferUsage::COPY_DST,
                MemoryLocation::GpuToCpu,
            ))
            .map_err(|e| format!("rb0: {e}"))?,
        env.dev
            .try_create_buffer(&BufferDescriptor::new(
                frame_bytes,
                BufferUsage::COPY_DST,
                MemoryLocation::GpuToCpu,
            ))
            .map_err(|e| format!("rb1: {e}"))?,
    ];

    let colors: [([f32; 4], [u8; 4]); 6] = [
        ([1.0, 0.0, 0.0, 1.0], [255, 0, 0, 255]),
        ([0.0, 1.0, 0.0, 1.0], [0, 255, 0, 255]),
        ([0.0, 0.0, 1.0, 1.0], [0, 0, 255, 255]),
        ([1.0, 1.0, 0.0, 1.0], [255, 255, 0, 255]),
        ([0.0, 1.0, 1.0, 1.0], [0, 255, 255, 255]),
        ([1.0, 1.0, 1.0, 1.0], [255, 255, 255, 255]),
    ];

    let mut tickets = [dotrs_gpu::SubmissionTicket(0); 2];
    let mut readback_verified = 0usize;
    let mut last_outcome = PresentOutcome::Presented;

    for (idx, &(col_f, exp_u8)) in colors.iter().enumerate() {
        let slot = idx % 2;
        if can_copy_src && tickets.get(slot).copied().unwrap_or_default().0 > 0 {
            let prev_exp = colors
                .get(idx.saturating_sub(2))
                .map(|c| c.1)
                .unwrap_or([0; 4]);
            let rb = rb_bufs
                .get(slot)
                .copied()
                .ok_or_else(|| String::from("rb"))?;
            let _ = env.dev.try_wait(
                tickets.get(slot).copied().unwrap_or_default(),
                5_000_000_000,
            );
            let mut px = vec![0u8; frame_bytes as usize];
            env.dev
                .try_read_buffer(rb, 0, &mut px)
                .map_err(|e| format!("readback slot {slot}: {e}"))?;
            let got = read_px_norm(&px, w as usize, (w as usize) / 2, (h as usize) / 2, fmt)?;
            if got != prev_exp {
                return Err(format!(
                    "フレーム {} Readback 不一致 ({kind}): got={got:?} exp={prev_exp:?}",
                    idx.saturating_sub(2)
                ));
            }
            readback_verified = readback_verified.saturating_add(1);
        }

        let frame = match env
            .dev
            .try_acquire_next_frame(sc, 5_000_000_000)
            .map_err(|e| format!("acquire #{idx}: {e}"))?
        {
            AcquireOutcome::Acquired(f) => f,
            other => return Err(format!("期待外の Acquire 結果 #{idx}: {other:?}")),
        };

        let mut enc = CommandEncoder::new();
        enc.try_texture_barrier(&[
            TextureBarrier::new(
                frame.texture,
                TextureLayout::Undefined,
                TextureLayout::ColorAttachment,
            ),
            TextureBarrier::new(
                depth_tex,
                TextureLayout::Undefined,
                TextureLayout::DepthStencilAttachment,
            ),
        ])
        .map_err(|e| format!("bar1 #{idx}: {e}"))?;
        enc.try_begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[ColorAttachment::clear(frame.view, [0.0, 0.0, 0.0, 1.0])],
            depth_stencil_attachment: Some(DepthStencilAttachment::clear_depth(depth_view, 1.0)),
            render_area: RenderArea::new(frame.width, frame.height),
        })
        .map_err(|e| format!("pass #{idx}: {e}"))?;
        enc.try_set_render_pipeline(pipe)
            .map_err(|e| format!("pipe #{idx}: {e}"))?;
        // 手前 z=0.25 を指定色で描画
        enc.try_set_push_constants(
            dotrs_gpu::ShaderStage::FRAGMENT,
            0,
            &push_color_bytes(col_f),
        )
        .map_err(|e| format!("pc1 #{idx}: {e}"))?;
        enc.try_draw(3, 1, 0, 0)
            .map_err(|e| format!("draw1 #{idx}: {e}"))?;
        // 奥 z=0.75 をマゼンタで描画（Early-Z で完全棄却される）
        enc.try_set_push_constants(
            dotrs_gpu::ShaderStage::FRAGMENT,
            0,
            &push_color_bytes([1.0, 0.0, 1.0, 1.0]),
        )
        .map_err(|e| format!("pc2 #{idx}: {e}"))?;
        enc.try_draw(3, 1, 3, 0)
            .map_err(|e| format!("draw2 #{idx}: {e}"))?;
        enc.try_end_render_pass()
            .map_err(|e| format!("end #{idx}: {e}"))?;

        if can_copy_src {
            let rb = rb_bufs
                .get(slot)
                .copied()
                .ok_or_else(|| String::from("rb"))?;
            enc.try_texture_barrier(&[TextureBarrier::new(
                frame.texture,
                TextureLayout::ColorAttachment,
                TextureLayout::TransferSrc,
            )])
            .map_err(|e| format!("to src #{idx}: {e}"))?;
            enc.try_copy_texture_to_buffer(
                frame.texture,
                rb,
                &[BufferTextureCopyRegion::new_2d(frame.width, frame.height)],
            )
            .map_err(|e| format!("copy #{idx}: {e}"))?;
            enc.try_texture_barrier(&[TextureBarrier::new(
                frame.texture,
                TextureLayout::TransferSrc,
                TextureLayout::PresentSrc,
            )])
            .map_err(|e| format!("to present #{idx}: {e}"))?;
        } else {
            enc.try_texture_barrier(&[TextureBarrier::new(
                frame.texture,
                TextureLayout::ColorAttachment,
                TextureLayout::PresentSrc,
            )])
            .map_err(|e| format!("to present #{idx}: {e}"))?;
        }

        let (tk, outcome) = env
            .dev
            .try_submit_and_present(enc, &frame)
            .map_err(|e| format!("submit_and_present #{idx} ({kind}): {e}"))?;
        last_outcome = outcome;
        if let Some(t_slot) = tickets.get_mut(slot) {
            *t_slot = tk;
        }
        let _ = exp_u8;
    }

    // 最終 2 スロットの Readback を検証
    if can_copy_src {
        for slot in 0..2usize {
            let idx = colors.len().saturating_sub(2).saturating_add(slot);
            let real_slot = idx % 2;
            let exp = colors.get(idx).map(|c| c.1).unwrap_or([0; 4]);
            let tk = tickets.get(real_slot).copied().unwrap_or_default();
            let _ = env.dev.try_wait(tk, 5_000_000_000);
            let rb = rb_bufs
                .get(real_slot)
                .copied()
                .ok_or_else(|| String::from("rb"))?;
            let mut px = vec![0u8; frame_bytes as usize];
            env.dev
                .try_read_buffer(rb, 0, &mut px)
                .map_err(|e| format!("final rb #{idx}: {e}"))?;
            let got = read_px_norm(&px, w as usize, (w as usize) / 2, (h as usize) / 2, fmt)?;
            if got != exp {
                return Err(format!(
                    "最終フレーム #{idx} Readback 不一致 ({kind}): got={got:?} exp={exp:?}"
                ));
            }
            readback_verified = readback_verified.saturating_add(1);
        }
    }

    let _ = env.dev.try_destroy_render_pipeline(pipe);
    let _ = env.dev.try_destroy_shader_module(fs);
    let _ = env.dev.try_destroy_shader_module(vs);
    let _ = env.dev.try_destroy_texture_view(depth_view);
    let _ = env.dev.try_destroy_texture(depth_tex);
    for rb in rb_bufs {
        let _ = env.dev.try_destroy_buffer(rb);
    }
    let _ = env.dev.try_destroy_swapchain(sc);
    env.cleanup();

    Ok(format!(
        "{kind}, {w}x{h} {fmt:?}, 6フレーム連続Present({last_outcome:?}), Readback完全一致={readback_verified}"
    ))
}

/// 実証テスト ②: 無停止 `oldSwapchain` リサイズ・旧 View `StaleHandle` 化・`0×0` 最小化復帰・中断フレーム安全回収
pub fn run_wsi_swapchain_reconfigure_and_minimize() -> Result<String, String> {
    let mut env = WsiTestEnv::create(64, 64)?;
    let kind = env.kind_label;
    let caps = env
        .dev
        .try_surface_capabilities(env.surface)
        .map_err(|e| format!("caps: {e}"))?;
    let can_copy_src = caps.supported_usage.contains(TextureUsage::COPY_SRC);
    let extra_usage = if can_copy_src {
        TextureUsage::COPY_SRC
    } else {
        TextureUsage(0)
    };
    let sc = env
        .dev
        .try_create_swapchain(
            &SwapchainDescriptor::new(env.surface, 64, 64)
                .with_format_preference(SurfaceFormatPreference::LinearPreferred)
                .with_present_mode(PresentMode::Fifo)
                .with_frames_in_flight(2)
                .with_extra_usage(extra_usage),
        )
        .map_err(|e| format!("sc create: {e}"))?;
    let fmt = env
        .dev
        .try_swapchain_format(sc)
        .map_err(|e| format!("fmt: {e}"))?;

    // 1. 64x64 で 1 フレーム提出（try_wait_idle は呼ばない）
    let f0 = match env
        .dev
        .try_acquire_next_frame(sc, 5_000_000_000)
        .map_err(|e| format!("acq0: {e}"))?
    {
        AcquireOutcome::Acquired(f) => f,
        other => return Err(format!("acq0 期待外: {other:?}")),
    };
    let old_view = f0.view;
    let mut e0 = CommandEncoder::new();
    e0.try_texture_barrier(&[TextureBarrier::new(
        f0.texture,
        TextureLayout::Undefined,
        TextureLayout::ColorAttachment,
    )])
    .map_err(|e| format!("e0 bar1: {e}"))?;
    e0.try_begin_render_pass(&RenderPassDescriptor {
        color_attachments: &[ColorAttachment::clear(f0.view, [1.0, 0.0, 0.0, 1.0])],
        depth_stencil_attachment: None,
        render_area: RenderArea::new(f0.width, f0.height),
    })
    .map_err(|e| format!("e0 pass: {e}"))?;
    e0.try_end_render_pass()
        .map_err(|e| format!("e0 end: {e}"))?;
    e0.try_texture_barrier(&[TextureBarrier::new(
        f0.texture,
        TextureLayout::ColorAttachment,
        TextureLayout::PresentSrc,
    )])
    .map_err(|e| format!("e0 bar2: {e}"))?;
    let (tk0, _) = env
        .dev
        .try_submit_and_present(e0, &f0)
        .map_err(|e| format!("present0: {e}"))?;

    // 2. 無停止リサイズ 64x64 -> 128x64（Win32 非表示 HWND も連動変更）
    env.resize_target(128, 64)?;
    let (new_w, new_h) = match env
        .dev
        .try_reconfigure_swapchain(sc, 128, 64)
        .map_err(|e| format!("reconfig 128x64: {e}"))?
    {
        ReconfigureOutcome::Ready { width, height, .. } => (width, height),
        other => return Err(format!("reconfig 128x64 期待外: {other:?}")),
    };
    if new_w != 128 || new_h != 64 {
        return Err(format!("リサイズ後寸法不一致: {new_w}x{new_h}"));
    }

    // 3. 旧 View が即 StaleHandle 化されること
    let mut stale_enc = CommandEncoder::new();
    stale_enc
        .try_begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[ColorAttachment::clear(old_view, [0.0; 4])],
            depth_stencil_attachment: None,
            render_area: RenderArea::new(64, 64),
        })
        .map_err(|e| format!("stale rec: {e}"))?;
    stale_enc
        .try_end_render_pass()
        .map_err(|e| format!("stale end: {e}"))?;
    let stale_cb = stale_enc
        .try_finish()
        .map_err(|e| format!("stale fin: {e}"))?;
    if !matches!(
        env.dev.try_submit(dotrs_gpu::QueueRole::Unified, &stale_cb),
        Err(e) if e.kind() == GpuErrorKind::StaleHandle
    ) {
        return Err(String::from(
            "リサイズ後の旧 View が StaleHandle で拒絶されませんでした",
        ));
    }

    // 4. 新サイズ 128x64 で描画＋新規領域 (112, 32) Readback 検証＋旧 Swapchain 回収確認
    let rb = env
        .dev
        .try_create_buffer(&BufferDescriptor::new(
            (new_w as u64)
                .saturating_mul(new_h as u64)
                .saturating_mul(4),
            BufferUsage::COPY_DST,
            MemoryLocation::GpuToCpu,
        ))
        .map_err(|e| format!("rb: {e}"))?;
    let f1 = match env
        .dev
        .try_acquire_next_frame(sc, 5_000_000_000)
        .map_err(|e| format!("acq1: {e}"))?
    {
        AcquireOutcome::Acquired(f) => f,
        other => return Err(format!("acq1 期待外: {other:?}")),
    };
    let mut e1 = CommandEncoder::new();
    e1.try_texture_barrier(&[TextureBarrier::new(
        f1.texture,
        TextureLayout::Undefined,
        TextureLayout::ColorAttachment,
    )])
    .map_err(|e| format!("e1 bar1: {e}"))?;
    e1.try_begin_render_pass(&RenderPassDescriptor {
        color_attachments: &[ColorAttachment::clear(f1.view, [0.0, 1.0, 0.0, 1.0])],
        depth_stencil_attachment: None,
        render_area: RenderArea::new(f1.width, f1.height),
    })
    .map_err(|e| format!("e1 pass: {e}"))?;
    e1.try_end_render_pass()
        .map_err(|e| format!("e1 end: {e}"))?;
    if can_copy_src {
        e1.try_texture_barrier(&[TextureBarrier::new(
            f1.texture,
            TextureLayout::ColorAttachment,
            TextureLayout::TransferSrc,
        )])
        .map_err(|e| format!("e1 to src: {e}"))?;
        e1.try_copy_texture_to_buffer(
            f1.texture,
            rb,
            &[BufferTextureCopyRegion::new_2d(f1.width, f1.height)],
        )
        .map_err(|e| format!("e1 copy: {e}"))?;
        e1.try_texture_barrier(&[TextureBarrier::new(
            f1.texture,
            TextureLayout::TransferSrc,
            TextureLayout::PresentSrc,
        )])
        .map_err(|e| format!("e1 to present: {e}"))?;
    } else {
        e1.try_texture_barrier(&[TextureBarrier::new(
            f1.texture,
            TextureLayout::ColorAttachment,
            TextureLayout::PresentSrc,
        )])
        .map_err(|e| format!("e1 to present: {e}"))?;
    }
    let (tk1, _) = env
        .dev
        .try_submit_and_present(e1, &f1)
        .map_err(|e| format!("present1: {e}"))?;
    let _ = env
        .dev
        .try_wait(tk0.max(tk1), 5_000_000_000)
        .map_err(|e| format!("wait01: {e}"))?;
    let _ = env
        .dev
        .try_collect_garbage()
        .map_err(|e| format!("gc01: {e}"))?;
    if can_copy_src {
        let mut px = vec![
            0u8;
            (new_w as usize)
                .saturating_mul(new_h as usize)
                .saturating_mul(4)
        ];
        env.dev
            .try_read_buffer(rb, 0, &mut px)
            .map_err(|e| format!("rb1 read: {e}"))?;
        let got = read_px_norm(&px, new_w as usize, 112, 32, fmt)?;
        if got != [0, 255, 0, 255] {
            return Err(format!("128x64 新規領域ピクセル不一致: {got:?}"));
        }
    }

    // 5. 0x0 最小化耐性と復帰確認
    if !matches!(
        env.dev
            .try_reconfigure_swapchain(sc, 0, 0)
            .map_err(|e| format!("minimize: {e}"))?,
        ReconfigureOutcome::Minimized
    ) {
        return Err(String::from("0x0 リサイズが Minimized を返しませんでした"));
    }
    if !matches!(
        env.dev
            .try_acquire_next_frame(sc, 1_000_000)
            .map_err(|e| format!("acq minimized: {e}"))?,
        AcquireOutcome::Minimized
    ) {
        return Err(String::from(
            "最小化中 Acquire が Minimized を返しませんでした",
        ));
    }
    env.resize_target(64, 64)?;
    if !matches!(
        env.dev
            .try_reconfigure_swapchain(sc, 64, 64)
            .map_err(|e| format!("restore 64x64: {e}"))?,
        ReconfigureOutcome::Ready {
            width: 64,
            height: 64,
            ..
        }
    ) {
        return Err(String::from(
            "最小化からの 64x64 復帰が Ready になりませんでした",
        ));
    }

    // 復帰直後に実描画・Present できることを確認
    let fr = match env
        .dev
        .try_acquire_next_frame(sc, 5_000_000_000)
        .map_err(|e| format!("acq restore: {e}"))?
    {
        AcquireOutcome::Acquired(f) => f,
        other => return Err(format!("acq restore 期待外: {other:?}")),
    };
    let mut er = CommandEncoder::new();
    er.try_texture_barrier(&[TextureBarrier::new(
        fr.texture,
        TextureLayout::Undefined,
        TextureLayout::ColorAttachment,
    )])
    .map_err(|e| format!("er bar1: {e}"))?;
    er.try_begin_render_pass(&RenderPassDescriptor {
        color_attachments: &[ColorAttachment::clear(fr.view, [0.0, 0.0, 1.0, 1.0])],
        depth_stencil_attachment: None,
        render_area: RenderArea::new(fr.width, fr.height),
    })
    .map_err(|e| format!("er pass: {e}"))?;
    er.try_end_render_pass()
        .map_err(|e| format!("er end: {e}"))?;
    er.try_texture_barrier(&[TextureBarrier::new(
        fr.texture,
        TextureLayout::ColorAttachment,
        TextureLayout::PresentSrc,
    )])
    .map_err(|e| format!("er bar2: {e}"))?;
    let (_, _) = env
        .dev
        .try_submit_and_present(er, &fr)
        .map_err(|e| format!("present restore: {e}"))?;

    // 6. 中断フレーム（Acquire 直後に未提出で Reconfigure -> Destroy）のセマフォ安全回収
    let _aborted1 = env
        .dev
        .try_acquire_next_frame(sc, 5_000_000_000)
        .map_err(|e| format!("aborted acq1: {e}"))?;
    let _ = env
        .dev
        .try_reconfigure_swapchain(sc, 64, 64)
        .map_err(|e| format!("reconfig after abort: {e}"))?;
    let _aborted2 = env
        .dev
        .try_acquire_next_frame(sc, 5_000_000_000)
        .map_err(|e| format!("aborted acq2: {e}"))?;
    let _ = env.dev.try_destroy_buffer(rb);
    env.dev
        .try_destroy_swapchain(sc)
        .map_err(|e| format!("destroy after abort: {e}"))?;
    env.cleanup();

    Ok(format!(
        "{kind}, 64x64->128x64無停止切替, 旧View=StaleHandle, 0x0最小化/復帰, 中断フレーム回収OK"
    ))
}
